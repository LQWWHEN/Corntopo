"""Native scanner coordinates and six tapered modes shared by the transport endpoints."""

import numpy as np
from scipy.ndimage import distance_transform_edt


def index_grid(shape):
    return np.moveaxis(np.indices(shape, dtype=np.float64), 0, -1)


def device_coordinates(shape, spacing_mm=.1, vertex_rc=(64., 64.)):
    row, column = np.moveaxis(index_grid(shape), -1, 0)
    return (column - vertex_rc[1]) * spacing_mm, (vertex_rc[0] - row) * spacing_mm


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
