"""Patient-excluded, query-regularized polar regression in a two-scale power flow."""

from collections import defaultdict
import math

import numpy as np
import torch
from torch import nn

from dataloader import numeric_features, read_raw_map
from model.curvature_flow import CurvatureFlow
from patient_cv import _labels_and_groups


# Clinical, annular means, annular second harmonics, aperture moments.
BLOCKS = (4, 3, 6, 9)
WIDTH = sum(BLOCKS)
N_TASKS = 2
STABLE_D = .1


def ring_basis():
    """Three disjoint device-centered annuli. The vertex has no orientation."""
    coord = (torch.arange(128, dtype=torch.float64) - 64) * .1
    y, x = torch.meshgrid(-coord, coord, indexing='ij')
    r2 = x.square() + y.square()
    radius = r2.sqrt()
    ring = torch.stack([(radius >= lo) & (radius < hi) for lo, hi in ((0, 1.5), (1.5, 3.), (3., 5.))])
    pair = torch.stack([x.square() - y.square(), 2 * x * y]) / r2.clamp_min(1e-12)
    basis = torch.cat([torch.ones_like(x)[None], pair])
    return (ring[:, None] * basis[None]).flatten(2)


def descriptors(pre, mask, clinical, basis):
    """Preoperative predictors, with missing aperture and power represented separately."""
    known = mask.bool()
    image = torch.where(known, pre, 0.).flatten(1).to(basis)
    matrix = basis.flatten(0, 1).T
    area = (known.flatten(1).to(basis) @ matrix).view(-1, 3, 3)
    moments = (image @ matrix).view(-1, 3, 3) / area[..., :1].clamp_min(1)
    means = moments[..., 0]
    # A constant visible surface must give zero shape even on an incomplete annulus.
    shape = 2 * (moments[..., 1:] - means[..., None] * area[..., 1:] / area[..., :1].clamp_min(1))
    aperture = area / basis[:, 0].sum(-1)[None, :, None]
    return torch.cat((clinical.to(basis), means, shape.flatten(1), aperture.flatten(1)), dim=1)


def feature_scale(values):
    """Use one variance per harmonic pair so its two coordinates have equal units."""
    variance = values.var(dim=0, unbiased=False)
    for start in (7, 9, 11, 14, 17, 20):
        variance[start:start+2] = variance[start:start+2].mean()
    return torch.where(variance > 1e-14, variance.sqrt(), 1.)


def sufficient_stats(x, q, patients):
    """Return full and patient-deleted normal equations. Only full totals enter a checkpoint."""
    members = defaultdict(list)
    for i, patient in enumerate(patients):
        members[patient].append(i)
    design = torch.cat((torch.ones_like(x[:, :1]), x), dim=1)
    length = q.norm(dim=-1)
    magnitude = torch.stack([length.sqrt(), torch.zeros_like(length)], dim=-1)
    direction = q / length[:, None].clamp_min(1e-8)
    target = torch.stack([magnitude, direction], dim=1)
    valid = torch.stack([torch.ones_like(length), (length >= STABLE_D).to(x)], dim=1)
    index = torch.empty(len(x), dtype=torch.long)
    for group, rows in enumerate(members.values()):
        index[rows] = group
    # Within each task a patient contributes unit mass split among the eligible eyes.
    counts = x.new_zeros(len(members), N_TASKS).index_add_(0, index, valid)
    if (counts.gt(0).sum(0) < 2).any():
        raise ValueError('Need at least two patients with defined targets for each regression')
    weight = valid / counts[index].clamp_min(1)
    right = torch.cat([design[:, None].expand(-1, N_TASKS, -1), target], dim=2)
    terms = weight[:, :, None, None] * design[:, None, :, None] * right[:, :, None, :]
    grouped = terms.new_zeros(len(members), *terms.shape[1:]).index_add_(0, index, terms)
    # Prefix and suffix sums never add the query patient's outcomes to its own support.
    zero = torch.zeros_like(grouped[:1])
    left = torch.cat((zero, grouped.cumsum(0)))
    right = torch.cat((grouped.flip(0).cumsum(0).flip(0), zero))
    return left[-1], (left[:-1] + right[1:])[index]


@torch.no_grad()
def fit_patient_ridge(args, frame, labels, image_stats, clinical_stats):
    """Use the training partition only. Patient identities and exclusions stay in memory."""
    _, patient, _ = _labels_and_groups(frame)
    support = {patient[label] for label in labels}
    if support.intersection(patient[label] for label in patient.keys() - set(labels)):
        raise ValueError('A patient spans training and held-out partitions')
    rows = frame.set_index('label_index').loc[labels]
    clinical = numeric_features(rows, args.conditions).astype(np.float32)
    clinical = ((clinical - np.asarray(clinical_stats['mean'], dtype=np.float32))
                / np.asarray(clinical_stats['std'], dtype=np.float32))
    values = []
    masks = []
    for label in labels:
        pre, seen = read_raw_map(args.data_root, 'FRONT', label, 'pre', args.image_size, args.invalid_zero)
        values.append(np.where(seen, (pre - image_stats['minimum']) / image_stats['scale'], 0.).astype(np.float32))
        masks.append(seen)
    x = descriptors(torch.from_numpy(np.stack(values))[:, None], torch.from_numpy(np.stack(masks))[:, None],
                    torch.from_numpy(clinical), ring_basis())
    center, scale = x.mean(0), feature_scale(x)
    q = torch.from_numpy(numeric_features(rows, args.sia_columns).astype(np.float32)).double()
    total, except_patient = sufficient_stats((x - center) / scale, q, [patient[label] for label in labels])
    stats = dict(center=center.tolist(), scale=scale.tolist(), normal=total.tolist())
    return stats, dict(zip(labels, except_patient.numpy(), strict=True))


class PatientRidge(nn.Module):
    """A different positive block penalty for each query and each clinical objective."""

    def __init__(self, stats):
        super().__init__()
        for key in ('center', 'scale', 'normal'):
            self.register_buffer(key, torch.tensor(stats[key], dtype=torch.float64), persistent=False)
        self.register_buffer('basis', ring_basis(), persistent=False)
        ids = torch.repeat_interleave(torch.arange(len(BLOCKS)), torch.tensor(BLOCKS))
        self.register_buffer('block', ids, persistent=False)
        self.register_buffer('strength', torch.tensor(BLOCKS, dtype=torch.float64) / 4., persistent=False)

    def solve(self, x, logits, normal):
        # Remove the intercept by centering within this patient's eligible support.
        mass = normal[..., 0, :1]
        means = normal[..., 0, 1:] / mass
        center = means[..., :WIDTH]
        moments = normal[..., 1:, 1:] / mass[..., None] - center[..., None] * means[..., None, :]
        covariance = moments[..., :WIDTH]
        cross = moments[..., WIDTH:]
        shrink = self.strength * torch.exp(math.log(16.) * logits.double().tanh())
        diagonal = shrink.index_select(-1, self.block)
        coefficients = torch.linalg.solve(covariance + torch.diag_embed(diagonal), cross)
        query = (x[:, None, :] - center).unsqueeze(-2)
        estimate = means[..., WIDTH:] + (query @ coefficients).squeeze(-2)
        magnitude = estimate[:, 0, 0].clamp_min(0).square()
        direction = estimate[:, 1]
        default = means[..., 1, WIDTH:]
        default = torch.where(default.norm(dim=-1, keepdim=True) > 1e-8, default, default.new_tensor([1., 0.]))
        direction = torch.where(direction.norm(dim=-1, keepdim=True) > 1e-8, direction, default)
        phase = torch.atan2(direction[:, 1], direction[:, 0])
        vector = magnitude[:, None] * torch.stack([phase.cos(), phase.sin()], dim=1)
        return tuple(t.to(logits) for t in (vector, magnitude, phase))

    def forward(self, pre, known, clinical, logits, training_reference=None):
        if self.training and training_reference is None:
            raise ValueError('Training requires a patient-excluded support')
        if not self.training and training_reference is not None:
            raise ValueError('Inference uses the complete training partition')
        normal = self.normal[None] if training_reference is None else training_reference
        x = (descriptors(pre, known, clinical, self.basis) - self.center) / self.scale
        return self.solve(x, logits.view(-1, N_TASKS, len(BLOCKS)), normal)


class PatientRidgeFlow(CurvatureFlow):
    """Keep the local power operator, train eight regularization outputs instead of a free polar head."""

    def __init__(self, args, stats):
        super().__init__(args, stats)
        self.ridge = PatientRidge(stats['patient_ridge'])
        output = nn.Linear(self.sia_readout[-1].in_features, N_TASKS * len(BLOCKS))
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        self.sia_readout[-1] = output

    def clinical_prediction(self, features, clinical, pre, known, training_reference):
        logits = self.sia_readout(self.sia_features(features, clinical))
        return self.ridge(pre, known, clinical, logits, training_reference)

    @torch.no_grad()
    def sample(self, pre, clinical=None, noise=None, steps=None, method=None, pre_mask=None):
        result = super().sample(pre, clinical, noise, steps, method, pre_mask)
        frozen = pre.new_zeros(len(pre), N_TASKS * len(BLOCKS))
        result['fixed_ridge_vector'] = self.ridge(pre, pre_mask, clinical, frozen)[0]
        return result
