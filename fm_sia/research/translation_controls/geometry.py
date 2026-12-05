"""Pentacam apex-relative translations on an ascending X, descending Y grid."""

import numpy as np
from scipy.ndimage import shift


SPACING_MM = 0.1
GRID_SIZE = 141
CENTER_COLUMNS = tuple(f'Cornea Center Pos {axis} (related to apex, [mm])' for axis in 'XY')


def translate(values, delta_xy_mm):
    """Move toward +X/right and +Y/up, retaining only valid bilinear support."""
    dx, dy = np.asarray(delta_xy_mm, dtype=np.float64)
    displacement = (-dy / SPACING_MM, dx / SPACING_MM)
    valid = np.isfinite(values)
    moved = shift(np.where(valid, values, 0), displacement, order=1, prefilter=False)
    support = shift(valid.astype(np.float64), displacement, order=1, prefilter=False)
    return np.where(support >= 1 - 1e-12, moved, np.nan)


def geometry_audit():
    """Verify signed, subpixel, boundary and missing-neighbor behavior."""
    row, col = np.indices((GRID_SIZE, GRID_SIZE), dtype=np.float64)
    physical_x, physical_y = (col - 70) * SPACING_MM, (70 - row) * SPACING_MM
    image = 3.1 * physical_x - 2.3 * physical_y + 0.2 * physical_x * physical_y
    image[70, 70] = np.nan
    np.testing.assert_array_equal(translate(image, (0, 0)), image)
    errors = []
    for dx, dy in [(0.2, 0.1), (-0.15, 0.075), (0.073, -0.119), (-0.22, -0.29)]:
        moved = translate(image, (dx, dy))
        x, y = physical_x - dx, physical_y - dy
        expected = 3.1 * x - 2.3 * y + 0.2 * x * y
        valid = np.isfinite(moved)
        np.testing.assert_allclose(moved[valid], expected[valid], atol=1e-12, rtol=0)
        errors.append(float(np.abs(moved[valid] - expected[valid]).max()))
        restored = translate(moved, (-dx, -dy))
        valid = np.isfinite(restored)
        np.testing.assert_allclose(restored[valid], image[valid], atol=1e-12, rtol=0)
    half = translate(image, (0.05, 0.05))
    assert not np.isfinite(half[69:71, 70:72]).any()
    assert np.count_nonzero(~np.isfinite(half[1:-1, 1:-1])) == 4
    assert not np.isfinite(half[:, 0]).any() and not np.isfinite(half[-1, :]).any()
    marker = np.zeros_like(image)
    marker[70, 70] = 1
    moved_marker = translate(marker, (0.2, 0.1))
    assert np.unravel_index(np.nanargmax(moved_marker), marker.shape) == (69, 72)
    return {'integer_and_subpixel_cases': len(errors), 'max_interpolation_error': max(errors),
            'identity_boundary_and_missing_neighbors': 'PASS'}
