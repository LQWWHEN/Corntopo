"""Deterministic point readouts from physical double-angle SIA samples."""

import numpy as np


TAU = 2 * np.pi


def _short_arc(left, right):
    return np.abs((left - right + np.pi) % TAU - np.pi)


def circular_l1_median(angles, anchor=None, *, tie_atol=1e-12):
    """Minimize mean shortest-arc distance, in radians, on the full circle."""
    angles = np.asarray(angles, dtype=np.float64)
    if angles.ndim != 1 or not angles.size or not np.isfinite(angles).all():
        raise ValueError('Expected at least one finite angle')
    if anchor is not None and not np.isfinite(anchor):
        raise ValueError('Expected a finite optional anchor')
    # Each shortest-arc term is linear between the sample and its antipode.
    # Adding the anchor covers a possible flat minimum containing it.
    knots = (angles, angles + np.pi) if anchor is None else (angles, angles + np.pi, [anchor])
    candidates = np.unique(np.concatenate(knots) % TAU)
    loss = _short_arc(candidates[:, None], angles).mean(axis=1)
    tied = candidates[loss <= loss.min() + tie_atol]
    if anchor is not None:
        distance = _short_arc(tied, anchor)
        tied = tied[distance <= distance.min() + tie_atol]
    return float(tied.min())


def point_readouts(center, members, *, stable_minimum_D=.1, axis_epsilon_D=1e-8, tie_atol=1e-12):
    """Use the same physical center and sample cloud for four task-specific point readouts."""
    center, members = (np.asarray(x, dtype=np.float64) for x in (center, members))
    if (center.shape != (2,) or members.ndim != 2 or members.shape[1] != 2 or not len(members)
            or not np.isfinite(center).all() or not np.isfinite(members).all()):
        raise ValueError('Expected a finite two-component center and nonempty (N,2) members')
    if not 0 < axis_epsilon_D < stable_minimum_D or not 0 <= tie_atol < np.pi:
        raise ValueError('Invalid direction stability or circular tie threshold')
    qnorm = np.linalg.norm(center)
    anchor = float(np.arctan2(center[1], center[0])) if qnorm > axis_epsilon_D else None
    magnitudes = np.linalg.norm(members, axis=1)
    stable = magnitudes >= stable_minimum_D
    magnitudes_mean, magnitudes_median = float(magnitudes.mean()), float(np.median(magnitudes))
    median_direction = anchor
    if stable.any():
        angles = np.arctan2(members[stable, 1], members[stable, 0])
        median_direction = circular_l1_median(angles, anchor, tie_atol=tie_atol)

    def vector(radius, phase):
        if radius <= axis_epsilon_D or phase is None:
            return np.zeros(2, dtype=np.float64)
        return radius * np.array([np.cos(phase), np.sin(phase)])

    return dict(vectors={'center': center,
                         'mean_radius_center_direction': vector(magnitudes_mean, anchor),
                         'median_radius_center_direction': vector(magnitudes_median, anchor),
                         'median_radius_circular_median': vector(magnitudes_median, median_direction)},
                raw_radius_mean=magnitudes_mean, raw_radius_median=magnitudes_median,
                stable_members=int(stable.sum()), used_center_fallback=not stable.any() and anchor is not None,
                center_has_direction=anchor is not None)
