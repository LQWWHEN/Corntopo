"""Local excess gradient error at the fixed eight-pixel coarse-grid boundaries."""

import numpy as np


def gradient_sums(prediction, target, reference, valid):
    """Return window count and seven-position energies in D² per pixel step.

    Each row contains squared correction, twice its product with the actual
    residual, squared residual and squared forecast error, in that order.
    """
    valid = np.asarray(valid, dtype=bool)
    fields = [np.asarray(image, dtype=np.float64) for image in (prediction, target, reference)]
    if valid.ndim != 2 or any(x.shape != valid.shape or not np.isfinite(x[valid]).all() for x in fields):
        raise ValueError('Expected aligned images with finite values on common support')
    correction, truth = [x - fields[2] for x in fields[:2]]
    totals = np.zeros((7, 4), dtype=np.float64)
    count = 0
    for axis in (0, 1):
        support, pred, actual = (np.moveaxis(x, axis, -1) for x in (valid, correction, truth))
        centers = np.arange(8, support.shape[1] - 3, 8)
        indices = centers[:, None] + np.arange(-4, 4)
        complete = support[:, indices].all(axis=-1)
        count += int(complete.sum())
        x = np.diff(pred[:, indices][complete], axis=-1)
        y = np.diff(actual[:, indices][complete], axis=-1)
        totals += np.stack([x*x, 2*x*y, y*y, (x-y)**2], axis=-1).sum(axis=0)
    return count, totals


def boundary_contrast(energies):
    """Center minus six neighboring positions, corrected by the P+M error."""
    excess = energies[..., 3] - energies[..., 2]
    return excess[..., 3] - excess[..., [0, 1, 2, 4, 5, 6]].mean(axis=-1)
