"""Learn two clinical feature maps through patient-deleted ridge and a shared power source."""

import hashlib

import numpy as np
import torch
from torch import nn

from dataloader import numeric_features, observed_preoperative_mask, read_raw_map
from model.aperture_moments import ApertureMoments
from model.curvature_flow import CurvatureFlow
from model.meridian_residual import fit_residual, meridian, rotate
from model.module_controls import aperture_active, feature_control, removes, silence_spectral_branch
from model.radius_cdf import BINS, conditional_median, cumulative_targets
from patient_cv import _labels_and_groups


RADIUS_DIM, PHASE_DIM = 19, 34
PENALTY = .2
STABLE = .1


def quadrature():
    """Normalized continuous ring weights, one- and two-cycle moments in device coordinates."""
    row, col = np.indices((128, 128))
    x, y = (col - 64) * .1, (64 - row) * .1
    r = np.hypot(x, y)
    unit = (x + 1j * y) / np.maximum(r, .1)
    basis = np.stack((np.ones_like(r), unit.real, unit.imag, (unit**2).real, (unit**2).imag))
    bands = np.exp(-.5 * ((r - np.array([.75, 2.25, 3.75])[:, None, None]) / .75)**2) * (r <= 4.5)
    bands /= bands.sum(axis=(1, 2), keepdims=True)
    return torch.from_numpy((bands[:, None] * basis).reshape(15, -1))


def moments(pre, mask, clinical, grid, correction=None, *, coverage=None):
    """Optional angular correction leaves the coverage, means and clinical inputs intact."""
    visible = mask.bool()
    observed = (visible.flatten(1).to(grid) @ grid.T).view(-1, 3, 5)
    image = torch.where(visible, pre, 0.).flatten(1).to(grid)
    totals = (image @ grid.T).view(-1, 3, 5)
    mass = observed[:, :, :1]
    full = grid.sum(dim=1).view(1, 3, 5)
    measured = observed if coverage is None else (coverage.flatten(1).to(grid) @ grid.T).view(-1, 3, 5)
    support = torch.cat([measured[:, :, :1], measured[:, :, 1:] - full[:, :, 1:]], dim=2)
    denom = mass.clamp_min(1e-15)
    mean = totals[:, :, :1] / denom
    angular = ((totals[:, :, 1:] - mean * observed[:, :, 1:]) / denom
               if correction is None else correction(pre, visible))
    power = torch.cat((mean, angular), dim=2)
    return torch.cat((clinical.to(grid), support.flatten(1), power.flatten(1)), dim=1)


def patient_references(patients, q):
    """Only an inclusion mask and the retained median enter each training example."""
    group = np.asarray(patients)
    magnitude = q.norm(dim=1).cpu().numpy()
    masks = {}
    for patient in dict.fromkeys(patients):
        keep = group != patient
        if not np.any(keep & (magnitude >= STABLE)):
            raise ValueError('Need a stable SIA vector after each patient deletion')
        masks[patient] = np.r_[keep.astype(np.float64), np.median(magnitude[keep])]
    return [masks[patient] for patient in patients]


@torch.no_grad()
def fit_split_kernel(args, frame, labels, image, clinical, device):
    """Build an in-memory support bank. Only predictor scales and a digest go to fold statistics."""
    _, patient, _ = _labels_and_groups(frame)
    groups = [patient[k] for k in labels]
    if set(groups).intersection(patient[k] for k in patient.keys() - set(labels)):
        raise ValueError('A patient spans training and held-out partitions')
    rows = frame.set_index('label_index').loc[labels]
    raw = numeric_features(rows, args.conditions).astype(np.float32)
    covariates = (raw - np.asarray(clinical['mean'], np.float32)) / np.asarray(clinical['std'], np.float32)
    values, masks = [], []
    for k in labels:
        pre, known = read_raw_map(args.data_root, 'FRONT', k, 'pre', args.image_size, args.invalid_zero)
        values.append(np.where(known, (pre - image['minimum']) / image['scale'], 0.).astype(np.float32))
        masks.append(known)
    grid = quadrature()
    correction = ApertureMoments(grid) if aperture_active(args) else None
    coverage = None
    if getattr(args, 'module_control', 'none') == 'observed_pre_coverage':
        seen = [observed_preoperative_mask(args.data_root, k, args.image_size, mask)
                for k, mask in zip(labels, masks, strict=True)]
        coverage = torch.from_numpy(np.stack(seen))[:, None]
    x = moments(torch.from_numpy(np.stack(values))[:, None], torch.from_numpy(np.stack(masks))[:, None],
                torch.from_numpy(covariates), grid, correction, coverage=coverage)
    center, std = x.mean(0), x.std(0, unbiased=False)
    scale = torch.where(std >= 1e-8, std, 1.)
    x = feature_control((x - center) / scale, getattr(args, 'module_control', 'none'))
    q = torch.from_numpy(numeric_features(rows, args.sia_columns)).double()
    references = patient_references(groups, q)
    if getattr(args, 'paired_shape_loss', False):
        sides = rows['pre_PATIENT_Eye'].str.strip().str.upper().map({'OD': 1., 'OS': -1.})
        if sides.isna().any():
            raise ValueError('Unknown eye side for shape supervision')
        references = [np.r_[ref, side] for ref, side in zip(references, sides, strict=True)]
    digest = hashlib.sha256()
    for array in (x.numpy(), q.numpy(), np.stack(references)):
        digest.update(np.ascontiguousarray(array, dtype='<f8').tobytes())
    stats = dict(center=center.tolist(), scale=scale.tolist(), support_sha256=digest.hexdigest())
    return stats, dict(zip(labels, references, strict=True)), (x.to(device), q.to(device))


def regress(z, y, include, intercept=None):
    """Batched slopes with support-specific centering and a separate location estimate."""
    weights = include / include.sum(1, keepdim=True)
    mean = weights @ z
    centered = z[None] - mean[:, None]
    left = (weights[..., None] * centered).transpose(1, 2)
    gram = left @ centered
    cross = left @ y
    regularizer = torch.eye(z.shape[1], device=z.device, dtype=z.dtype) * PENALTY
    slopes = torch.linalg.solve(gram + regularizer, cross)
    location = weights @ y if intercept is None else intercept
    bias = location - (mean[:, None] @ slopes).squeeze(1)
    return torch.cat((bias[:, None], slopes), dim=1)


def solve_pair(features, q, references, *, joint_reweight=False, radius_cdf=False, frame=None,
               magnitude_features=None):
    """Fit each retained bank, optionally sharing a single residual weight across both tasks."""
    radius, phase = features
    length = q.norm(dim=1, keepdim=True)
    if references is None:
        include = q.new_ones(1, len(q))
        # torch.median returns the lower value for an even support.
        mid = len(q) // 2
        middle = length.flatten().sort().values[(len(q)-1)//2:mid+1].mean().view(1, 1)
    else:
        include, middle = references[:, :-1], references[:, -1:]
    stable = include * (length.T >= STABLE).to(include)
    unit = q / length.clamp_min(1e-12)
    # The input-routing control widens only magnitude regression. The local
    # direction residual below still uses the original 19-coordinate map.
    amplitude_x = radius if magnitude_features is None else magnitude_features
    radial = (regress(amplitude_x, cumulative_targets(length), include) if radius_cdf
              else regress(amplitude_x, length, include, middle))
    axial = regress(phase, unit, stable)
    if frame is not None:
        residual = unit[None] - (axial[:, :1] + phase[None] @ axial[:, 1:])
        local = fit_residual(radius, frame, residual, stable, PENALTY)
        return radial, torch.cat((axial, local), dim=1)
    if not joint_reweight:
        return radial, axial

    # Within each patient-deleted bank, score support eyes under that bank's initial fit.
    fitted_r = (radial[:, :1] + radius[None] @ radial[:, 1:]).squeeze(-1).clamp_min(0.)
    fitted_u = axial[:, :1] + phase[None] @ axial[:, 1:]
    radial_error = ((fitted_r - length.T) / middle.clamp_min(STABLE)).square()
    axial_error = (fitted_u - unit[None]).square().sum(-1)
    distance_sq = (radial_error + stable * axial_error) / (1. + stable)
    weight = torch.rsqrt(1. + distance_sq)
    return (regress(radius, length, include * weight, middle),
            regress(phase, unit, stable * weight))


def polar(features, coefficients, *, radius_cdf=False, frame=None, magnitude_features=None):
    def apply(x, w):
        return w[:, 0] + (x[:, None] @ w[:, 1:]).squeeze(1)
    score = apply(features[0] if magnitude_features is None else magnitude_features, coefficients[0])
    amplitude = conditional_median(score) if radius_cdf else score.squeeze(1).clamp_min(0.)
    split = features[1].shape[1] + 1
    raw = apply(features[1], coefficients[1][:, :split])
    if frame is not None:
        local = apply(features[0], coefficients[1][:, split:])
        raw = raw + rotate(frame, local)
    unit = torch.where(raw.norm(dim=-1, keepdim=True) > 1e-10, raw, raw.new_tensor([1., 0.]))
    angle = torch.atan2(unit[:, 1], unit[:, 0])
    vector = amplitude[:, None] * torch.stack((angle.cos(), angle.sin()), dim=1)
    return vector, amplitude, angle


def branch(width):
    mapping = nn.Sequential(nn.Linear(width, 24), nn.SiLU(), nn.Linear(24, width), nn.Tanh())
    nn.init.zeros_(mapping[2].weight)
    nn.init.zeros_(mapping[2].bias)
    return mapping


class SplitKernelFlow(CurvatureFlow):
    """Two nonlinear maps define the inner products for regression and modulate the image FNO."""

    def __init__(self, args, stats):
        super().__init__(args, stats)
        del self.sia_readout
        self.joint_reweight = getattr(args, 'joint_support_reweight', False)
        self.radius_cdf = getattr(args, 'radius_cdf', False)
        self.meridian_residual = getattr(args, 'meridian_residual', False) and not removes(
            self.module_control, 'without_residual')
        for key in ('center', 'scale'):
            values = torch.tensor(stats['split_kernel'][key], dtype=torch.float64)
            self.register_buffer('input_' + key, values, persistent=False)
        self.register_buffer('grid_weights', quadrature(), persistent=False)
        self.aperture = ApertureMoments(self.grid_weights) if aperture_active(args) else None
        if self.module_control == 'without_spectral':
            for layer in self.unet.fno.fno_blocks.convs:
                layer.register_forward_hook(silence_spectral_branch)
        self.radial_map = branch(RADIUS_DIM)
        self.phase_map = branch(PHASE_DIM)
        self.modulation = nn.Linear(RADIUS_DIM + PHASE_DIM, 128, bias=False)
        self.register_buffer('ready', torch.tensor(False))
        for prefix in ('fit_', 'fixed_'):
            width = BINS - 1 if self.radius_cdf and prefix == 'fit_' else 1
            dim = PHASE_DIM if self.module_control == 'radius_also_power' else RADIUS_DIM
            self.register_buffer(prefix + 'radius', torch.zeros(1, dim+1, width, dtype=torch.float64))
            rows = PHASE_DIM + 1 + (RADIUS_DIM + 1 if self.meridian_residual else 0)
            self.register_buffer(prefix + 'direction', torch.zeros(1, rows, 2, dtype=torch.float64))
        self.training_support = None

    def transform(self, x):
        # The support and query frames are computed from the unmodified x.
        # Only the readout and its learned modulation lose the power coordinates.
        if self.module_control == 'without_direct_power':
            x = feature_control(x, 'without_power')
        base = (x[:, :RADIUS_DIM], x)
        changes = (self.radial_map(base[0].float()), self.phase_map(base[1].float()))
        if removes(self.module_control, 'linear_readout'):
            return base, torch.cat(changes, dim=1)
        return tuple(z + dz for z, dz in zip(base, changes, strict=True)), torch.cat(changes, dim=1)

    def magnitude_features(self, features, x):
        """Expose existing standardized power moments only to the scalar ridge."""
        if self.module_control == 'radius_also_power':
            return torch.cat((features[0], x[:, RADIUS_DIM:]), dim=1)
        return None

    def frame(self, x, *, isotropic=False):
        if not self.meridian_residual:
            return None
        raw = x * self.input_scale + self.input_center
        return meridian(raw, self.scale, isotropic=isotropic or self.module_control == 'fixed_frame')

    @torch.no_grad()
    def compile_support(self):
        """Refresh the frozen readouts at validation time, before selection and serialization."""
        x, q = self.training_support
        mapped, _ = self.transform(x)
        matched = self.joint_reweight or self.radius_cdf or self.meridian_residual
        control = mapped if matched else (x[:, :RADIUS_DIM], x)
        for name, z in [('fit_', mapped), ('fixed_', control)]:
            a, d = solve_pair(z, q, None, joint_reweight=self.joint_reweight and name == 'fit_',
                              radius_cdf=self.radius_cdf and name == 'fit_',
                              frame=self.frame(x, isotropic=name == 'fixed_'),
                              magnitude_features=self.magnitude_features(z, x))
            getattr(self, name + 'radius').copy_(a)
            getattr(self, name + 'direction').copy_(d)
        self.ready.fill_(True)

    def inputs(self, pre, mask, clinical):
        coverage = None
        if self.module_control == 'observed_pre_coverage':
            pre, coverage = pre.split(1, dim=1)
        raw = moments(pre, mask, clinical, self.grid_weights, self.aperture, coverage=coverage)
        return feature_control((raw - self.input_center) / self.input_scale, self.module_control)

    def image_condition(self, pre, clinical, change):
        if removes(self.module_control, 'without_spatial'):
            zeros = pre.new_zeros((len(pre), 64, *pre.shape[-2:]))
            embedding, tokens = self.unet.clinical_encoder(clinical)
            spatial = self.unet.clinical_fusion(zeros, embedding, tokens)
        elif self.module_control == 'without_film':
            spatial = self.unet.project_features(self.condition_encoder(pre))
        else:
            spatial = self.unet.prepare_condition(self.condition_encoder(pre), clinical)
        if removes(self.module_control, 'without_bridge'):
            return spatial
        gain, offset = (.1 * self.modulation(change).tanh())[:, :, None, None].chunk(2, dim=1)
        return spatial * (1 + gain) + offset

    def fields(self, pre, clinical, pre_mask, training_reference=None):
        known = pre_mask.to(pre)
        pre = torch.where(known.bool(), pre, 0.)
        inputs = self.inputs(pre, known, clinical)
        if self.module_control == 'observed_pre_coverage':
            pre = pre[:, :1]
        reference = pre if removes(self.module_control, 'without_mean') else pre + self.reference(pre, known)
        query, change = self.transform(inputs)
        if self.training:
            if training_reference is None or self.training_support is None:
                raise ValueError('Training requires patient-excluded regression support')
            self.ready.fill_(False)
            x, q = self.training_support
            support, _ = self.transform(x)
            coefficients = solve_pair(support, q, training_reference, joint_reweight=self.joint_reweight,
                                      radius_cdf=self.radius_cdf, frame=self.frame(x),
                                      magnitude_features=self.magnitude_features(support, x))
        else:
            if training_reference is not None or not self.ready.item():
                raise ValueError('Evaluation requires the compiled full training fold')
            coefficients = self.fit_radius, self.fit_direction
        values = polar(query, coefficients, radius_cdf=self.radius_cdf, frame=self.frame(inputs),
                       magnitude_features=self.magnitude_features(query, inputs))
        prediction = tuple(t.to(pre) for t in values)
        condition = self.image_condition(pre, clinical, change)
        coeff = self.unet.velocity(torch.cat((reference, condition), dim=1))
        source = (coeff[:, :1] * known if removes(self.module_control, 'without_smoothing')
                  else self.grid.smooth(coeff[:, :1], known))
        return reference, source, None, prediction

    @torch.no_grad()
    def sample(self, pre, clinical=None, noise=None, steps=None, method=None, pre_mask=None):
        output = super().sample(pre, clinical, noise, steps, method, pre_mask)
        x = self.inputs(pre, pre_mask, clinical)
        matched = self.joint_reweight or self.radius_cdf or self.meridian_residual
        control = self.transform(x)[0] if matched else (x[:, :RADIUS_DIM], x)
        fixed = polar(control, (self.fixed_radius, self.fixed_direction), frame=self.frame(x, isotropic=True),
                      magnitude_features=self.magnitude_features(control, x))
        output['fixed_ridge_vector'] = fixed[0].to(pre)
        return output
