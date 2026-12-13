"""High-pass skill orthogonal to the observed eye's fixed smoothing controls."""

import numpy as np

try:
    from .paired_metrics import masked_gaussian
    from .smooth_subspace import smoothing_basis
except ImportError:
    from paired_metrics import masked_gaussian
    from smooth_subspace import smoothing_basis


def highpass(columns, common):
    """Apply the same common-aperture operator to each column in valid-pixel order."""
    canvas = np.zeros(common.shape, dtype=np.float64)
    values = np.empty_like(columns, dtype=np.float64)
    for i in range(columns.shape[1]):
        canvas[common] = columns[:, i]
        values[:, i] = columns[:, i] - masked_gaussian(canvas, common, 2.)[common]
    return values


def score_highpass(pre, mean_change, post, predictions, observed, common):
    """Energy columns match smooth_subspace.readouts. Projection follows filtering."""
    common = np.asarray(common, dtype=bool)
    observed = np.asarray(observed, dtype=bool)
    p, m, y = [np.asarray(x, dtype=np.float64) for x in (pre, mean_change, post)]
    original = smoothing_basis(p, m, observed, common)
    directions = highpass(original, common)
    u, sv, _ = np.linalg.svd(directions, full_matrices=False)
    # H annihilates constant fields. Do not retain numerical null directions.
    basis = u[:, sv > max(1e-12, 1e-10 * sv[0])]
    anchor = p[common] + m[common]
    fields = [y[common] - anchor]
    fields.extend(np.asarray(arr, dtype=np.float64)[common] - anchor for arr in predictions)
    raw = highpass(np.column_stack(fields), common)
    if not np.isfinite(raw).all():
        raise ValueError('High-pass observations must be finite on the paired region')
    residual = raw - basis @ (basis.T @ raw)

    def squares(matrix):
        return np.sum(matrix[:, 0] ** 2), np.sum((matrix[:, :1] - matrix[:, 1:]) ** 2, axis=0)

    return np.column_stack(np.broadcast_arrays(*squares(raw), *squares(residual))), basis.shape[1]
