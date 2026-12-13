"""Compare PRE-only translated and diameter-normalized coordinates on fixed pixels."""

from dataclasses import dataclass

import numpy as np

from multifield import coefficients, mean_where


@dataclass(frozen=True)
class Inputs:
    front: np.ndarray
    front_valid: np.ndarray
    clinical: np.ndarray
    geometry: np.ndarray  # X and Y of the center relative to the apex, horizontal WTW in mm
    auxiliary_common_pixels: None = None


def landmarks(geometry):
    return np.isfinite(geometry).all(axis=1) & (geometry[:, 2] > 0)


def sampling_grid(shape, protocol):
    row, col = np.indices(shape)
    cy, cx = protocol['vertex']
    x = (col - cx) * protocol['grid_mm']
    y = (cy - row) * protocol['grid_mm']
    disk = np.hypot(x, y) <= protocol['aperture_mm']
    return disk, np.column_stack((x[disk], y[disk]))


def moment_pair(xy, values, valid, protocol):
    """Weight coordinates analytically, keeping the same native samples in all frames."""
    x, y = xy.T
    radius = np.hypot(x, y)
    unit = (x + 1j * y) / np.maximum(radius, protocol['angular_core_mm'])
    quadrature = np.column_stack((unit.real, unit.imag, (unit**2).real, (unit**2).imag))
    distance = radius[:, None] - np.asarray(protocol['band_centers_mm'])
    weights = np.exp(-.5 * (distance / protocol['band_width_mm'])**2)
    weights = mean_where(weights, weights.sum(axis=0))
    observed = valid[:, None] * weights
    coverage = observed.sum(axis=0)
    support = np.column_stack((coverage, (observed - weights).T @ quadrature))
    mass = mean_where(observed, coverage)
    signal = np.where(valid, values, 0.).astype(np.float64)
    mean = signal @ mass
    angular = (mass * (signal[:, None] - mean)).T @ quadrature
    return support.ravel(), np.column_stack((mean, angular)).ravel()


def features(data, diameter, protocol):
    disk, xy = sampling_grid(data.front.shape[1:], protocol)
    exists = landmarks(data.geometry)
    info = np.where(exists[:, None], data.geometry, [0., 0., diameter])
    base = np.column_stack((data.clinical, info, exists))
    blocks = {arm: [] for arm in protocol['arms'] if arm != 'PM'}
    for clinical, (dx, dy, width), field, mask in zip(
            base, info, data.front[:, disk], data.front_valid[:, disk], strict=True):
        relative = xy - [dx, dy]
        grids = dict(native=xy, xy=relative, size=relative * (diameter / width))
        for frame, grid in grids.items():
            support, power = moment_pair(grid, field, mask, protocol)
            blocks['support_' + frame].append(np.concatenate((clinical, support)))
            blocks['power_' + frame].append(np.concatenate((clinical, support, power)))
    return {name: np.stack(rows) for name, rows in blocks.items()}, exists


def fit(train, post, post_valid, q, protocol, build_features=features):
    present = landmarks(train.geometry)
    if not present.any():
        raise ValueError('No complete training landmarks')
    diameter = np.median(train.geometry[present, 2])
    designs, _ = build_features(train, diameter, protocol)
    paired = train.front_valid & post_valid
    difference = np.where(paired, post - train.front, 0.)
    mean = mean_where(difference.sum(0, dtype=np.float64), paired.sum(0))
    residual = np.where(paired, difference - mean, 0.)
    magnitude = np.linalg.norm(q, axis=1)
    stable = magnitude >= protocol['stable_axis_D']
    directions = q[stable] / magnitude[stable, None]
    if not len(directions) or np.linalg.norm(directions.mean(0)) < 1e-12:
        raise ValueError('A stable training direction is required')
    direction = directions.mean(0)
    state = dict(diameter=diameter, average_change=mean, reference_support=paired.any(0),
                 median_magnitude=np.median(magnitude), direction=direction,
                 train_complete=present.sum())
    targets = np.column_stack((residual.reshape(len(q), -1), magnitude - magnitude.mean()))
    penalty = protocol['ridge_penalty_per_row']
    for name, raw in designs.items():
        centers = raw.mean(0)
        spread = raw.std(0)
        scale = np.where(spread < 1e-8, 1., spread)
        x = (raw - centers) / scale
        reference = x[stable].mean(0)
        state[name + '_centers'] = centers
        state[name + '_scale'] = scale
        state[name + '_stable'] = reference
        state[name + '_map_mag'] = coefficients(x, targets, penalty)
        state[name + '_phase'] = coefficients(x[stable] - reference, directions - direction, penalty)
    return state


def predict(queries, state, protocol, build_features=features):
    known = queries.front_valid
    anchor = np.where(known, queries.front + state['average_change'], 0.)
    direction = state['direction']
    reference_q = state['median_magnitude'] * direction / np.linalg.norm(direction)
    outputs = {'PM': (anchor.astype(np.float32), np.broadcast_to(reference_q, (len(anchor), 2)))}
    designs, present = build_features(queries, float(state['diameter']), protocol)
    for name, raw in designs.items():
        x = (raw - state[name + '_centers']) / state[name + '_scale']
        delta = x @ state[name + '_map_mag']
        image = np.where(known, anchor + delta[:, :-1].reshape(anchor.shape), 0.)
        magnitude = np.maximum(state['median_magnitude'] + delta[:, -1], 0.)
        phase = direction + (x - state[name + '_stable']) @ state[name + '_phase']
        unit = mean_where(phase, np.linalg.norm(phase, axis=1, keepdims=True))
        outputs[name] = (image.astype(np.float32), magnitude[:, None] * unit)
    diagnostics = dict(train_complete=int(state['train_complete']), complete=int(present.sum()),
                       fallback=int((~present).sum()), train_diameter_mm=float(state['diameter']),
                       columns={key: raw.shape[1] for key, raw in designs.items()})
    return outputs, diagnostics
