"""Synthetic reference for a masked power field with transport and a local source."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt


@dataclass(frozen=True)
class Endpoint:
    power_D: np.ndarray
    departure_rc: np.ndarray
    advected_change_D: np.ndarray
    source_change_D: np.ndarray
    reliable_path: np.ndarray


def index_grid(shape):
    return np.moveaxis(np.indices(shape, dtype=np.float64), 0, -1)


def device_coordinates(shape, spacing_mm=.1, vertex_rc=(64., 64.)):
    row, column = np.moveaxis(index_grid(shape), -1, 0)
    return (column - vertex_rc[1]) * spacing_mm, (vertex_rc[0] - row) * spacing_mm


def sample_bilinear(field, valid, rc):
    """Evaluate only footprints with all nonzero-weight neighbours observed."""
    array = np.asarray(field, dtype=np.float64)
    valid, rc = np.asarray(valid, dtype=bool), np.asarray(rc, dtype=np.float64)
    if valid.ndim != 2 or array.shape[:2] != valid.shape or rc.shape[-1:] != (2,):
        raise ValueError('Incompatible scalar/vector grid, valid mask or coordinate shape')
    finite = np.isfinite(rc).all(axis=-1)
    limit = np.asarray(valid.shape) - 1
    inside = finite & (rc >= 0).all(axis=-1) & (rc <= limit).all(axis=-1)
    points = np.clip(np.where(finite[..., None], rc, 0.), 0., limit)
    base = np.floor(points).astype(np.intp)
    fraction = points - base
    tail = (None,) * (array.ndim - 2)
    result = np.zeros((*rc.shape[:-1], *array.shape[2:]), dtype=np.float64)
    normalizer = np.zeros(rc.shape[:-1], dtype=np.float64)
    reliable = inside.copy()
    for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)):
        r = np.minimum(base[..., 0] + dr, limit[0])
        c = np.minimum(base[..., 1] + dc, limit[1])
        weight = (fraction[..., 0] if dr else 1 - fraction[..., 0]) * (
            fraction[..., 1] if dc else 1 - fraction[..., 1])
        observed = valid[r, c]
        contributes = weight > 1e-12
        reliable &= ~contributes | observed
        used = observed & contributes
        result += np.where(used[(Ellipsis, *tail)], array[r, c], 0.) * weight[(Ellipsis, *tail)]
        normalizer += np.where(used, weight, 0.)
    reliable &= normalizer > 0
    denominator = np.where(reliable, normalizer, 1.)
    sampled = result / denominator[(Ellipsis, *tail)]
    return np.where(reliable[(Ellipsis, *tail)], sampled, 0.), reliable


def stationary_velocity_modes(valid, spacing_mm=.1, vertex_rc=(64., 64.), radius_mm=4.):
    """Six tapered planar modes in the order x, y, rotation, dilation and two shears."""
    valid = np.asarray(valid, dtype=bool)
    if valid.ndim != 2 or not valid.any() or min(spacing_mm, radius_mm) <= 0:
        raise ValueError('Expected an observed two-dimensional physical grid')
    x, y = device_coordinates(valid.shape, spacing_mm, vertex_rc)
    x, y = x / radius_mm, y / radius_mm
    one, zero = np.ones_like(x), np.zeros_like(x)
    modes = np.stack([np.stack((u, v), axis=-1)
                      for u, v in ((one, zero), (zero, one), (-y, x), (x, y), (x, -y), (y, x))])
    distance = distance_transform_edt(np.pad(valid, 1, constant_values=False))[1:-1, 1:-1] * spacing_mm
    blend = np.clip((distance - .50) / .50, 0., 1.)
    taper = blend ** 2 * (3 - 2 * blend)
    return modes * taper[None, ..., None]


def bounded_velocity(coefficients_mm, modes, limit_mm=.30):
    """Scale the complete field together, preserving its mode combination."""
    coeff, basis = np.asarray(coefficients_mm, dtype=np.float64), np.asarray(modes, dtype=np.float64)
    if (coeff.shape != (6,) or basis.ndim != 4 or basis.shape[0] != 6 or basis.shape[-1] != 2
            or not np.isfinite(coeff).all() or not np.isfinite(basis).all() or limit_mm <= 0):
        raise ValueError('Expected six finite coefficients, planar modes and a positive speed cap')
    velocity = np.einsum('k,khwc->hwc', coeff, basis)
    maximum = np.linalg.norm(velocity, axis=-1).max()
    return velocity * (min(1., limit_mm / maximum) if maximum else 1.)


def _gradient(field, valid, spacing_mm):
    """Central differences in physical x-right, y-up convention, on complete stencils."""
    support = np.zeros_like(valid, dtype=bool)
    support[1:-1, 1:-1] = (valid[1:-1, 1:-1] & valid[1:-1, :-2] & valid[1:-1, 2:]
                           & valid[:-2, 1:-1] & valid[2:, 1:-1])
    finite = np.where(valid, field, 0.)
    dx, dy = np.zeros_like(finite), np.zeros_like(finite)
    dx[1:-1, 1:-1] = (finite[1:-1, 2:] - finite[1:-1, :-2]) / (2 * spacing_mm)
    dy[1:-1, 1:-1] = (finite[:-2, 1:-1] - finite[2:, 1:-1]) / (2 * spacing_mm)
    return np.where(support[..., None], np.stack((dx, dy), axis=-1), 0.), support


def tangent_modes(pre_D, valid, modes, spacing_mm=.1):
    grad, complete = _gradient(np.asarray(pre_D, dtype=np.float64), np.asarray(valid, dtype=bool), spacing_mm)
    return -np.einsum('khwc,hwc->khw', modes, grad), complete


def remove_tangent_component(source_D, templates, support, relative_cutoff=1e-5):
    """Fix a local endpoint gauge using only observed preoperative gradient templates."""
    source = np.asarray(source_D, dtype=np.float64)
    templates, support = np.asarray(templates, dtype=np.float64), np.asarray(support, dtype=bool)
    if templates.shape[1:] != source.shape or support.shape != source.shape or relative_cutoff <= 0:
        raise ValueError('Incompatible endpoint source and tangent subspace')
    design = templates[:, support].T
    if not len(design):
        return source.copy(), 0
    vectors, values, _ = np.linalg.svd(design, full_matrices=False)
    basis = vectors[:, values > (relative_cutoff * values[0])] if len(values) else vectors
    result = source.copy()
    result[support] -= basis @ (basis.T @ source[support])
    return result, basis.shape[1]


def _check_endpoint_fields(pre_D, valid, velocity_xy, source_D):
    pre, source = np.asarray(pre_D, dtype=np.float64), np.asarray(source_D, dtype=np.float64)
    valid, velocity = np.asarray(valid, dtype=bool), np.asarray(velocity_xy, dtype=np.float64)
    if (valid.ndim != 2 or not valid.any() or pre.shape != valid.shape or source.shape != valid.shape
            or velocity.shape != (*valid.shape, 2)):
        raise ValueError('Expected one native power map, mask, source and two-component velocity')
    if not (np.isfinite(pre[valid]).all() and np.isfinite(source[valid]).all() and np.isfinite(velocity[valid]).all()):
        raise ValueError('Expected finite inputs on all observed preoperative pixels')
    return pre, valid, velocity, source


def integrate_endpoint(pre_D, valid, velocity_xy, source_D, *, spacing_mm=.1, steps=8):
    """Pull back power once and integrate a stationary Eulerian source on the trajectories."""
    pre, valid, velocity, source = _check_endpoint_fields(pre_D, valid, velocity_xy, source_D)
    if type(steps) is not int or steps < 1 or spacing_mm <= 0:
        raise ValueError('Expected a positive step count and pixel spacing')
    origin = index_grid(valid.shape)
    rc = origin.copy()
    rc_velocity = np.stack((-velocity[..., 1], velocity[..., 0]), axis=-1) / spacing_mm
    available = valid.copy()
    integrated = np.zeros(valid.shape, dtype=np.float64)
    step = 1. / steps
    for _ in range(steps):
        v_start, ok_start = sample_bilinear(rc_velocity, valid, rc)
        middle = rc - .5 * step * v_start
        v_middle, ok_middle = sample_bilinear(rc_velocity, valid, middle)
        at_middle, ok_source = sample_bilinear(source, valid, middle)
        available &= ok_start & ok_middle & ok_source
        rc -= step * v_middle
        integrated += step * at_middle
    moved, ok_pre = sample_bilinear(pre, valid, rc)
    available &= ok_pre
    change = np.where(available, moved - pre, 0.)
    # Retain the original scoring support. A failed path reverts to local addition.
    source_change = np.where(available, integrated, np.where(valid, source, 0.))
    departure = np.where(available[..., None], rc, origin)
    return Endpoint(np.where(valid, pre + change + source_change, 0.), departure, change, source_change, available)


def linear_endpoint(pre_D, valid, velocity_xy, source_D, *, spacing_mm=.1):
    """First-order expansion in v of power pullback and source quadrature."""
    pre, valid, velocity, source = _check_endpoint_fields(pre_D, valid, velocity_xy, source_D)
    if spacing_mm <= 0:
        raise ValueError('Expected positive pixel spacing')
    grad_pre, complete = _gradient(pre, valid, spacing_mm)
    grad_source, _ = _gradient(source, valid, spacing_mm)
    advected = np.where(complete, -np.sum(velocity * grad_pre, axis=-1), 0.)
    increment = np.where(valid, source - .5 * np.where(complete, np.sum(velocity * grad_source, axis=-1), 0.), 0.)
    return advected, increment


def gauged_prediction(pre_D, valid, mean_change_D, advected_D, endpoint_source_D, modes, spacing_mm=.1):
    """Add fixed Eulerian reference and project only the endpoint source off the pre-op tangent."""
    valid = np.asarray(valid, dtype=bool)
    templates, support = tangent_modes(pre_D, valid, modes, spacing_mm)
    source, rank = remove_tangent_component(endpoint_source_D, templates, support)
    prediction = np.where(valid, np.asarray(pre_D) + mean_change_D + advected_D + source, 0.)
    return prediction, np.where(valid, source, 0.), rank


def inverse_jacobian_determinant(departure_rc):
    row, column = np.moveaxis(departure_rc, -1, 0)
    dr_dr, dr_dc = np.gradient(row)
    dc_dr, dc_dc = np.gradient(column)
    return dr_dr * dc_dc - dr_dc * dc_dr


def axial_vector(magnitude_D, angle_deg):
    phase = np.deg2rad(2 * (np.asarray(angle_deg, dtype=np.float64) % 180))
    return np.asarray(magnitude_D)[..., None] * np.stack((np.cos(phase), np.sin(phase)), axis=-1)


def axial_error(predicted_q, observed_q, eps=1e-8):
    predicted, observed = (np.asarray(q, dtype=np.float64) for q in (predicted_q, observed_q))
    enough_true = np.linalg.norm(observed, axis=-1) > eps
    enough_pred = np.linalg.norm(predicted, axis=-1) > eps
    def axis(q):
        return .5 * np.rad2deg(np.arctan2(q[..., 1], q[..., 0]))
    delta = np.abs((axis(predicted) - axis(observed) + 90) % 180 - 90)
    return np.where(enough_true, np.where(enough_pred, delta, 90.), np.nan)
