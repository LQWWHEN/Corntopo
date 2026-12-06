"""Closed-form multifield controls on anonymous numeric arrays and patient clusters."""

from dataclasses import dataclass
import hashlib

import numpy as np
import torch
from sklearn.decomposition import PCA


@dataclass(frozen=True)
class Inputs:
    front: np.ndarray
    front_valid: np.ndarray
    clinical: np.ndarray
    back: np.ndarray
    pachy: np.ndarray
    back_coverage: np.ndarray
    pachy_coverage: np.ndarray
    auxiliary_common_pixels: np.ndarray | None = None


SLOTS = {'A': ('front', 'clinical'), 'B': ('front', 'clinical', 'extra'),
         'C': ('front', 'clinical', 'support', 'back', 'pachy'),
         'D': ('front', 'clinical', 'extra', 'support', 'back', 'pachy'),
         'S_A': ('front', 'clinical', 'support'), 'S_B': ('front', 'clinical', 'extra', 'support')}
TERMS = ('front', 'clinical', 'extra', 'support', 'back', 'pachy')


def mean_where(total, count):
    return np.divide(total, count, out=np.zeros_like(total, dtype=np.float64), where=count > 0)


def pool_map(values, valid, width):
    rows, h, w = values.shape
    shape = (rows, h // width, width, w // width, width)
    total = np.where(valid, values, 0.).reshape(shape).sum((2, 4), dtype=np.float64)
    count = valid.reshape(shape).sum((2, 4))
    averages = mean_where(total, count)
    return np.where(count > 0, averages, np.nan).reshape(rows, -1), count.reshape(rows, -1) / width**2


def feature_blocks(data, box_pixels):
    front = pool_map(data.front, data.front_valid, box_pixels)[0]
    return dict(front=front, clinical=data.clinical[:, :4], extra=data.clinical[:, 4:],
                support=np.hstack((data.back_coverage, data.pachy_coverage)), back=data.back, pachy=data.pachy)


def fit_features(blocks, rank):
    params = {}
    for name in TERMS:
        x = blocks[name]
        finite = np.isfinite(x)
        fill = mean_where(np.where(finite, x, 0.).sum(axis=0), finite.sum(axis=0))
        complete = np.where(finite, x, fill)
        params[f'{name}_fill'] = fill
        if name not in ('clinical', 'extra'):
            basis = PCA(n_components=rank, svd_solver='full').fit(complete)
            vectors = basis.components_.copy()
            vectors[basis.singular_values_ < 1e-8] = 0.
            params[f'{name}_vectors'] = vectors
            params[f'{name}_pca_mean'] = basis.mean_
            complete = (complete - basis.mean_) @ vectors.T
        scale = complete.std(axis=0)
        params[f'{name}_scale'] = np.where(scale < 1e-8, 1., scale)
        params[f'{name}_mean'] = complete.mean(axis=0)
    return params


def transform(blocks, params):
    result = {}
    for name in TERMS:
        x = blocks[name]
        x = np.where(np.isfinite(x), x, params[f'{name}_fill'])
        if f'{name}_vectors' in params:
            x = (x - params[f'{name}_pca_mean']) @ params[f'{name}_vectors'].T
        result[name] = (x - params[f'{name}_mean']) / params[f'{name}_scale']
    return result


def design(transformed, arm):
    return np.hstack([transformed[name] if name in SLOTS[arm] else np.zeros_like(transformed[name])
                      for name in TERMS])


def coefficients(x, y, penalty_per_row):
    scale = len(x) * penalty_per_row
    return np.linalg.solve(x.T @ x + scale * np.eye(x.shape[1]), x.T @ y)


def fit(train, post, post_valid, q, protocol):
    mask = train.front_valid & post_valid
    differences = np.where(mask, post - train.front, 0.)
    average_change = mean_where(differences.sum(0, dtype=np.float64), mask.sum(0))
    residual = np.where(mask, differences - average_change, 0.)
    blocks = feature_blocks(train, protocol['box_pixels'])
    state = fit_features(blocks, protocol['pca_rank_per_block'])
    transformed = transform(blocks, state)
    magnitude = np.linalg.norm(q, axis=1)
    stable = magnitude >= protocol['stable_axis_D']
    directions = q[stable] / magnitude[stable, None]
    direction_center = directions.mean(axis=0)
    norm = np.linalg.norm(direction_center)
    if not len(directions) or not np.isfinite(norm) or norm == 0:
        raise ValueError('Stable training directions cannot define the required polar reference')
    state.update(average_change=average_change, reference_support=mask.any(0),
                 median_magnitude=np.asarray(np.median(magnitude)), direction_center=direction_center)
    targets = np.column_stack((residual.reshape(len(q), -1), magnitude - magnitude.mean()))
    for name in SLOTS:
        x = design(transformed, name)
        stable_x_mean = x[stable].mean(axis=0)
        state[f'{name}_direction_mean'] = stable_x_mean
        state[f'{name}_power_radius'] = coefficients(x, targets, protocol['ridge_penalty_per_row'])
        state[f'{name}_directions'] = coefficients(x[stable] - stable_x_mean, directions - direction_center,
                                                     protocol['ridge_penalty_per_row'])
    return state


def predict(data, state, protocol):
    known = data.front_valid
    anchor = np.where(known, data.front + state['average_change'], 0.)
    direction_center = state['direction_center']
    constant_q = state['median_magnitude'] * direction_center / np.linalg.norm(direction_center)
    outputs = {'PM': (anchor.astype(np.float32), np.broadcast_to(constant_q, (len(anchor), 2)))}
    transformed = transform(feature_blocks(data, protocol['box_pixels']), state)
    for name in SLOTS:
        x = design(transformed, name)
        image_mag = x @ state[f'{name}_power_radius']
        residual = image_mag[:, :-1].reshape(anchor.shape)
        image = np.where(known, anchor + residual, 0.).astype(np.float32)
        magnitude = np.maximum(0., state['median_magnitude'] + image_mag[:, -1])
        direction = direction_center + (x - state[f'{name}_direction_mean']) @ state[f'{name}_directions']
        unit = mean_where(direction, np.linalg.norm(direction, axis=1, keepdims=True))
        outputs[name] = (image, magnitude[:, None] * unit)
    return outputs


def prediction_hash(outputs, arms):
    digest = hashlib.sha256()
    for arm in arms:
        digest.update(arm.encode('ascii'))
        for value in outputs[arm]:
            digest.update(np.asarray(value, dtype='<f8', order='C').tobytes())
    return digest.hexdigest()


def score(data, post, post_valid, q, outputs, state, image_scale, protocol):
    from metrics import MetricAccumulator, axis_details

    valid = data.front_valid & post_valid
    true_q = q.astype(np.float32)
    pixel_counts = valid.sum(axis=(1, 2))
    stable = np.linalg.norm(true_q.astype(np.float64), axis=1) >= protocol['stable_axis_D']
    target_magnitude = np.linalg.norm(true_q.astype(np.float64), axis=1)
    scores, bootstrap_rows = {}, {}
    for arm in protocol['arms']:
        predicted, q_hat = outputs[arm]
        accum = MetricAccumulator(image_scale)
        accum.update(*(torch.from_numpy(value[:, None]) for value in (predicted, post, valid)),
                     torch.from_numpy(q_hat.copy()), torch.from_numpy(true_q))
        scores[arm] = accum.compute()
        delta = np.where(valid, predicted.astype(np.float64) - post, 0.)
        image_mae = np.abs(delta).sum(axis=(1, 2))
        squared = np.square(delta).sum()
        if arm == 'PM':
            anchor_sse = squared
        scores[arm]['PM_residual_skill'] = float(1 - squared / anchor_sse)
        magnitude_error = np.abs(np.linalg.norm(q_hat, axis=1) - target_magnitude)
        vector_squared = np.square(q_hat - true_q).sum(axis=1)
        orientation = axis_details(q_hat, true_q)['error']
        stable_axis = np.where(stable, np.nan_to_num(orientation, nan=90.), 0.)
        bootstrap_rows[arm] = np.column_stack((image_mae, magnitude_error, vector_squared, stable_axis))
    coverage = dict(eyes=len(q), pixels=int(pixel_counts.sum()), axis_nonzero=int((target_magnitude > 1e-8).sum()),
                    axis_stable=int(stable.sum()), pixels_without_reference=int((valid & ~state['reference_support']).sum()))
    if data.auxiliary_common_pixels is not None:
        coverage['BACK_PAC_supported_pixels'] = int((valid & data.auxiliary_common_pixels).sum())
    denominators = np.column_stack((pixel_counts, np.ones(len(q)), np.ones(len(q)), stable))
    return scores, coverage, bootstrap_rows, denominators


def aggregate(folds, arms):
    return {arm: {key: dict(mean=float(np.mean(values)), std=float(np.std(values)))
                  for key in folds[0]['metrics'][arm]
                  if None not in (values := [fold['metrics'][arm][key] for fold in folds])} for arm in arms}


def paired_intervals(folds, aggregate_metrics, protocol):
    """Reuse each drawn patient count across arms and folds, then remeasure fold scores."""
    seed, repetitions = (protocol['bootstrap'][key] for key in ('seed', 'repetitions'))
    rng = np.random.default_rng(seed)
    clusters = np.unique(np.concatenate([patients for patients, _, _ in folds]))
    draws = rng.multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters)), size=repetitions)
    attrs = protocol['primary_metrics']
    arms = protocol['arms']
    summaries = {arm: np.zeros((repetitions, len(attrs))) for arm in arms}
    keep = np.ones(repetitions, dtype=bool)
    for patients, terms, denominators in folds:
        weights = draws[:, np.searchsorted(clusters, patients)]
        weighted = weights @ denominators
        valid = (weighted > 0).all(axis=1)
        keep &= valid
        for arm in arms:
            measured = mean_where(weights @ terms[arm], weighted)
            measured[:, 2] = np.sqrt(measured[:, 2])
            summaries[arm] += measured / len(folds)
    result = {}
    for new, old in protocol['contrasts']:
        delta = (summaries[new] - summaries[old])[keep]
        lower, upper = np.quantile(delta, (.025, .975), axis=0)
        result[f'{new}-{old}'] = {key: dict(
            delta=aggregate_metrics[new][key]['mean'] - aggregate_metrics[old][key]['mean'],
            lo95=float(lo), hi95=float(hi), replicates=int(keep.sum()))
            for key, lo, hi in zip(attrs, lower, upper, strict=True)}
    return result
