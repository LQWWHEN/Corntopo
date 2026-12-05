"""Conditional flow on the product of a finite image function span and SIA."""

import numpy as np
from scipy.linalg import solve_triangular
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from dataloader import fit_mean_power_change, numeric_features, read_raw_map
from model.fm_sia import JointFlowMatching


RANK = 16
RIDGE = 1e-3
COEFFICIENT_STD_FLOOR_FRACTION = 0.05
POOL_SIZE = 8
WIDTH = 128
AXIS_MIN_D = 0.1
AXIS_EPSILON_D = 1e-3
SUPERVISED_RIDGE_PER_CASE = .2
PREOPERATIVE_STD_FLOOR = 1e-8


def preoperative_features(pre, clinical, pre_mask):
    """Share the original condition features between basis fitting and the flow."""
    valid_fraction = F.adaptive_avg_pool2d(pre_mask.to(pre), (POOL_SIZE, POOL_SIZE))
    supported = torch.where(pre_mask.bool(), pre, 0.)
    pooled = F.adaptive_avg_pool2d(supported, (POOL_SIZE, POOL_SIZE)) / valid_fraction.clamp_min(1e-8)
    return torch.cat((pooled.flatten(1), valid_fraction.flatten(1), clinical), dim=1)


def supervised_function_basis(features, residual, rank=RANK):
    """Leading output directions of rank-constrained ridge on centered training rows."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(residual, dtype=np.float64)
    x = x - x.mean(0)
    y = y - y.mean(0)
    scale = x.std(0)
    x = np.divide(x, scale, out=np.zeros_like(x), where=scale > PREOPERATIVE_STD_FLOOR)
    penalty = SUPERVISED_RIDGE_PER_CASE * len(x)
    gram = x.T @ x + penalty * np.eye(x.shape[1])
    factor = np.linalg.cholesky(gram)
    explained = solve_triangular(factor, x.T @ y, lower=True)
    _, singular_values, right_vectors = np.linalg.svd(explained, full_matrices=False)
    threshold = np.finfo(singular_values.dtype).eps * max(explained.shape) * singular_values[0]
    if rank > len(singular_values) or singular_values[rank - 1] <= threshold:
        raise ValueError(f'Training features do not identify {rank} supervised output directions')
    return right_vectors[:rank], singular_values[:rank]


def _masked_coefficients(residual, mask, basis):
    mask = mask.flatten(1).to(residual)
    values = residual.flatten(1)
    masked_basis = basis[None] * mask[:, None, :]
    gram = masked_basis @ basis.T
    diagonal = RIDGE * torch.eye(len(basis), dtype=basis.dtype, device=basis.device)
    rhs = basis @ torch.where(mask.bool(), values, 0).unsqueeze(-1)
    return torch.linalg.solve(gram + diagonal, rhs).squeeze(-1)


def fit_function_stats(args, train_labels, image_stats, *, dataframe=None, clinical_stats=None):
    """Fit the image basis and coefficient normalization on the supplied training rows."""
    size = args.image_size
    if size != 128 or len(train_labels) <= RANK:
        raise ValueError('The joint function flow requires 128×128 maps and over 16 training pairs')
    supervised = getattr(args, 'supervised_function_basis', False)
    if supervised and (dataframe is None or clinical_stats is None):
        raise ValueError('The supervised basis needs training rows and fold clinical normalization')
    scale = image_stats['scale']
    mean_change = np.asarray(image_stats.get('mean_change') if 'mean_change' in image_stats
                             else fit_mean_power_change(args, train_labels, scale), dtype=np.float32)
    residual = np.empty((len(train_labels), size * size), dtype=np.float32)
    mask = np.empty_like(residual, dtype=bool)
    if supervised:
        preoperative = np.empty((len(train_labels), 1, size, size), dtype=np.float32)
        preoperative_mask = np.empty_like(preoperative, dtype=bool)
    for index, label in enumerate(train_labels):
        pre, pre_valid = read_raw_map(args.data_root, 'FRONT', label, 'pre', size, args.invalid_zero)
        post, post_valid = read_raw_map(args.data_root, 'FRONT', label, 'post', size, args.invalid_zero)
        valid = pre_valid & post_valid
        mask[index] = valid.ravel()
        residual[index] = np.where(valid, (post - pre) / scale - mean_change, 0).ravel()
        if supervised:
            preoperative[index, 0] = np.where(pre_valid, (pre - image_stats['minimum']) / scale, 0.)
            preoperative_mask[index, 0] = pre_valid

    with threadpool_limits(limits=1, user_api='blas'):
        if supervised:
            rows = dataframe.set_index('label_index').loc[train_labels]
            clinical = numeric_features(rows, args.conditions).astype(np.float32)
            clinical = ((clinical - np.asarray(clinical_stats['mean'], dtype=np.float32)) /
                        np.asarray(clinical_stats['std'], dtype=np.float32))
            features = preoperative_features(torch.from_numpy(preoperative), torch.from_numpy(clinical),
                                             torch.from_numpy(preoperative_mask)).numpy()
            basis, singular_values = supervised_function_basis(features, residual)
        else:
            _, singular_values, basis = randomized_svd(residual, n_components=RANK, n_oversamples=10,
                                                        n_iter=5, random_state=42, flip_sign=False)
    # QR roundoff can leave tiny loadings at pixels absent from every training pair.
    basis[:, ~mask.any(axis=0)] = 0
    extrema = np.abs(basis).argmax(axis=1)
    basis *= np.sign(basis[np.arange(RANK), extrema])[:, None]
    basis = np.ascontiguousarray(basis, dtype=np.float32)
    coefficient_batches = []
    for start in range(0, len(train_labels), 16):
        end = start + 16
        coefficient_batches.append(_masked_coefficients(torch.from_numpy(residual[start:end]),
                                    torch.from_numpy(mask[start:end]), torch.from_numpy(basis)).numpy())
    coefficients = np.concatenate(coefficient_batches)
    coefficient_std = coefficients.std(axis=0)
    floor = max(float(coefficient_std.max()) * COEFFICIENT_STD_FLOOR_FRACTION, 1e-8)
    residual_energy = np.square(residual, dtype=np.float64).sum()
    extra = {}
    if supervised:
        # The energy is the raw zero-filled target projected onto the stored basis.
        with threadpool_limits(limits=1, user_api='blas'):
            projection = residual.astype(np.float64) @ basis.astype(np.float64).T
        energy = np.square(projection).sum(0)
        extra = dict(basis_kind='supervised_ridge',
                     supervised_ridge_per_case=SUPERVISED_RIDGE_PER_CASE,
                     supervised_ridge_penalty=SUPERVISED_RIDGE_PER_CASE * len(train_labels),
                     supervised_singular_values=singular_values.tolist())
    else:
        energy = np.square(singular_values, dtype=np.float64)
    return dict(rank=RANK, mean_change=mean_change.tolist(), basis=basis.tolist(),
                coefficient_mean=coefficients.mean(axis=0).tolist(),
                coefficient_std=np.maximum(coefficient_std, floor).tolist(),
                training_energy_fraction=(energy / max(residual_energy, 1e-16)).tolist(), **extra)


class JointFunctionFlow(JointFlowMatching):
    """Represent both outcomes by the endpoint of one shared 18-coordinate ODE."""

    uses_preoperative_mask = True

    def __init__(self, args, stats):
        super().__init__(None, None, stats['sia']['mean'], stats['sia']['std'],
                         sample_steps=args.sample_steps, method=args.ode_solver,
                         lambda_vector=args.lambda_vector, lambda_sia=args.lambda_sia)
        if args.image_size != 128 or args.ode_solver != 'euler':
            raise ValueError('Joint function flow uses native 128×128 maps and the Euler solver')
        scope = stats['function_flow']
        if scope['rank'] != RANK:
            raise ValueError('Unexpected fixed function rank')
        if getattr(args, 'supervised_function_basis', False) != (scope.get('basis_kind') == 'supervised_ridge'):
            raise ValueError('The fitted function basis differs from the run configuration')
        self.state_dim = RANK + 2
        self.axis_weight = args.lambda_axis
        for key in ('mean_change', 'basis', 'coefficient_mean', 'coefficient_std'):
            self.register_buffer(key, torch.as_tensor(scope[key], dtype=torch.float32))
        self.condition_encoder = nn.Sequential(
            nn.Linear(2 * POOL_SIZE**2 + len(args.conditions), WIDTH), nn.SiLU(),
            nn.Linear(WIDTH, WIDTH), nn.SiLU(),
        )
        self.velocity = self.make_velocity()

    def make_velocity(self):
        return nn.Sequential(
            nn.Linear(WIDTH + self.state_dim + 3, WIDTH), nn.SiLU(),
            nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, self.state_dim),
        )

    def encode_preoperative(self, pre, clinical, pre_mask):
        return self.condition_encoder(preoperative_features(pre, clinical, pre_mask))

    def field(self, state, t, condition):
        phase = t * (2 * torch.pi)
        time_features = torch.stack((t, phase.sin(), phase.cos()), dim=1)
        return self.velocity(torch.cat((condition, state, time_features), dim=1))

    def encode_target(self, pre, post, q, common_mask):
        residual = post - pre - self.mean_change
        coeff = _masked_coefficients(residual, common_mask, self.basis)
        return torch.cat(((coeff - self.coefficient_mean) / self.coefficient_std,
                          (q - self.sia_mean) / self.sia_std), dim=1)

    def physical_vector(self, latent):
        return self.sia_mean + latent[:, RANK:] * self.sia_std

    def decode_endpoint(self, latent, pre, pre_mask):
        coefficients = latent[:, :RANK] * self.coefficient_std + self.coefficient_mean
        residual = (coefficients @ self.basis).reshape_as(pre)
        prediction = torch.where(pre_mask.bool(), pre + self.mean_change + residual, 0.)
        vector = self.physical_vector(latent)
        return dict(pred=prediction, sia_vector=vector, sia=vector.norm(dim=1), latent=latent)

    def physical_losses(self, clean, q):
        predicted = self.physical_vector(clean)
        target_magnitude, magnitude = q.norm(dim=1), predicted.norm(dim=1)
        magnitude_loss = F.l1_loss(magnitude, target_magnitude)
        eligible = target_magnitude >= AXIS_MIN_D
        direction_cosine = F.cosine_similarity(predicted, q, dim=1, eps=AXIS_EPSILON_D)
        axis_loss = ((1 - direction_cosine) * eligible).sum() / eligible.sum().clamp_min(1)
        return magnitude_loss, axis_loss

    def latent_losses(self, condition, target, q, t, noise):
        time = t[:, None]
        state = noise.lerp(target, time)
        velocity = self.field(state, t, condition)
        clean = state + (1 - time) * velocity
        error = (velocity - (target - noise)).square()
        loss_image = error[:, :RANK].mean()
        loss_vector = error[:, RANK:].mean()
        loss_sia, loss_axis = self.physical_losses(clean, q)
        loss = loss_image + self.lambda_vector * loss_vector + self.lambda_sia * loss_sia + self.axis_weight * loss_axis
        return dict(loss=loss, loss_image=loss_image, loss_vector=loss_vector,
                    loss_sia=loss_sia, loss_axis=loss_axis)

    def forward(self, pre, post, sia_vector=None, clinical=None, mask=None, t=None, noise=None,
                sia_magnitude=None, pre_mask=None, training_reference=None):
        if any(value is None for value in (sia_vector, clinical, mask, pre_mask)):
            raise ValueError('Joint function flow needs a physical vector and preoperative/common masks')
        if t is None:
            t = torch.rand(len(pre), dtype=pre.dtype, device=pre.device)
        if noise is None:
            noise = torch.randn(len(pre), self.state_dim, dtype=pre.dtype, device=pre.device)
        target = self.encode_target(pre, post, sia_vector, mask)
        condition = self.encode_preoperative(pre, clinical, pre_mask)
        return self.latent_losses(condition, target, sia_vector, t, noise)

    @torch.no_grad()
    def sample(self, pre, clinical=None, noise=None, steps=None, method=None, pre_mask=None):
        if clinical is None or pre_mask is None:
            raise ValueError('Sampling requires the preoperative mask and clinical conditions')
        steps = self.sample_steps if steps is None else steps
        if steps < 1 or method not in (None, 'euler'):
            raise ValueError('Joint function flow requires a positive Euler step count')
        state = (torch.randn(len(pre), self.state_dim, dtype=pre.dtype, device=pre.device)
                 if noise is None else noise.to(pre))
        if state.shape != (len(pre), self.state_dim) or not torch.isfinite(state).all():
            raise ValueError('Joint function flow needs finite [B, 18] noise')
        condition = self.encode_preoperative(pre, clinical, pre_mask)
        for index in range(steps):
            time = pre.new_full((len(pre),), index / steps)
            state = state + self.field(state, time, condition) / steps
        return self.decode_endpoint(state, pre, pre_mask)


class AffineJointFunctionFlow(JointFunctionFlow):
    """Propagate the conditional mean through affine image/SIA dynamics."""

    def make_velocity(self):
        # Image self-slopes, SIA-to-image, image-to-SIA, SIA self-matrix, bias.
        output_size = RANK + 2 * RANK + 2 * RANK + 4 + self.state_dim
        return nn.Sequential(
            nn.Linear(WIDTH + 3, WIDTH), nn.SiLU(),
            nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, output_size),
        )

    def evaluation_source(self, labels, seed, sample_index):
        return torch.zeros(len(labels), self.state_dim)

    def field(self, state, t, condition):
        phase = t * (2 * torch.pi)
        time_features = torch.stack((t, phase.sin(), phase.cos()), dim=1)
        coefficients = self.velocity(torch.cat((condition, time_features), dim=1))
        slopes, from_q, from_image, q_matrix, bias = coefficients.split(
            (RANK, 2 * RANK, 2 * RANK, 4, self.state_dim), dim=1)
        image, q = state.split((RANK, 2), dim=1)
        image_velocity = slopes * image + (from_q.reshape(-1, RANK, 2) @ q.unsqueeze(-1)).squeeze(-1)
        q_velocity = (from_image.reshape(-1, 2, RANK) @ image.unsqueeze(-1)
                      + q_matrix.reshape(-1, 2, 2) @ q.unsqueeze(-1)).squeeze(-1)
        return bias + torch.cat((image_velocity, q_velocity), dim=1)
