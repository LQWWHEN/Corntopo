"""Matched native and aperture-adjusted angular power features under four prespecified sectors."""

import numpy as np
import torch

from model.split_kernel import ApertureMoments, moments, quadrature
from patient_ridge_scores import eye_rows, reduce_totals

ANCHOR, TRIAL = '090', '098'
SEED, DRAWS = 98, 2000
AXIS = 'Axis_ge_0p1D_MAE_deg'


def sectors():
    """Four 60 degree gaps in device coordinates, leaving the optical center observed."""
    y, x = np.mgrid[64:-64:-1, -64:64]
    theta = np.arctan2(y, x)
    centers = np.deg2rad([45, 135, 225, 315])[:, None, None]
    keep = (np.cos(theta - centers) < np.cos(np.pi / 6)) | ((x == 0) & (y == 0))
    return torch.from_numpy(keep[:, None])


@torch.no_grad()
def sensitivity(pre, mask):
    """Return one RMS displacement per eye and estimator, in raw power units."""
    x = torch.as_tensor(pre, dtype=torch.float64, device='cpu')
    m = torch.as_tensor(mask, dtype=torch.bool, device='cpu')
    if x.ndim != 3 or x.shape[1:] != (128, 128) or x.shape != m.shape or not torch.isfinite(x[m]).all():
        raise ValueError('Expected finite observed values on the native grid')
    x, m = x[:, None], m[:, None]
    grid = quadrature()
    correction = ApertureMoments(grid)
    dummy = x.new_zeros(len(x), 4)

    def features(visible):
        native = moments(x, visible, dummy, grid)[:, 19:].reshape(-1, 3, 5)[:, :, 1:]
        return torch.stack((native, correction(x, visible)), dim=1)

    full = features(m)
    shifts = torch.stack([features(m & keep) - full for keep in sectors()], dim=2)
    scores = shifts.square().mean((2, 3, 4)).sqrt().numpy()
    return {name:scores[:, j] for j,name in enumerate((ANCHOR,TRIAL))}


def summarize(folds):
    """Paired patient bootstrap. Sector repeats stay inside the eye-level score."""
    names = ANCHOR, TRIAL
    if len(folds) != 3:
        raise ValueError('Require the three prespecified folds')
    people = sorted({p for ids, *_ in folds for p in ids})
    n = len(people)
    index = {p:i for i,p in enumerate(people)}
    sums = np.zeros((3, n, 2, 16))
    for f,(ids, y, predictions, drift) in enumerate(folds):
        if len(ids) != len(y) or len(ids) == 0 or set(predictions) != set(names) or set(drift) != set(names):
            raise ValueError('Need the two initial models on the same eyes')
        for j,name in enumerate(names):
            d = np.asarray(drift[name], dtype=float)
            if d.shape != (len(ids),) or not np.isfinite(d).all() or np.any(d < 0):
                raise ValueError('Expected one finite nonnegative RMS score for each eye')
            np.add.at(sums[f, :, j], [index[i] for i in ids], np.column_stack((eye_rows(predictions[name], y), d)))

    def reduce(a):
        stats = reduce_totals(a[..., :15])
        stats['shift_D'] = a[..., 15] / stats['n']
        return stats

    raw = reduce(sums.sum(axis=1))
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=DRAWS)
    draws = reduce(np.einsum('bp,fpmd->bfmd', weights, sums, optimize=True))

    def describe(values, boot):
        return dict(folds=values.tolist(), mean=float(values.mean()), sd=float(values.std()),
                    ci95=np.quantile(boot.mean(1), [.025, .975]).tolist())

    aggregates = {name:{k:describe(v[:, j], draws[k][..., j]) for k,v in raw.items()} for j,name in enumerate(names)}
    gains = {k:describe(raw[k][:, 0] - raw[k][:, 1], draws[k][..., 0] - draws[k][..., 1])
             for k in ('shift_D', AXIS, 'SIA_MAE', 'Vector_RMSE')}
    supported = {k:gains[k]['ci95'][0] > 0 and sum(v > 0 for v in gains[k]['folds']) >= 2 for k in ('shift_D', AXIS)}
    return dict(aggregates=aggregates, gains=gains, supported=supported, joint=all(supported.values()),
                patients=n, bootstrap_draws=DRAWS, seed=SEED)
