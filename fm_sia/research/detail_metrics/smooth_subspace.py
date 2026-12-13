"""Attribute paired squared-error reduction to fixed smoothing operations and their complement."""

import numpy as np

try:
    from .paired_metrics import masked_gaussian
except ImportError:
    from paired_metrics import masked_gaussian


SCALES = (1., 2., 4.)  # 0.1, 0.2 and 0.4 mm
BOOTSTRAP_DRAWS = 2000
SEED = 2026


def smoothing_basis(pre, mean_change, observed, common):
    """Use only preoperative information to construct columns, then restrict the score's support."""
    if not common.any() or (common & ~observed).any():
        raise ValueError('Expected a nonempty common subset of preoperative support')
    columns = [np.ones(int(common.sum()), dtype=np.float64)]
    for field in (pre, mean_change):
        a = np.asarray(field, dtype=np.float64)
        columns.append(a[common])
        columns.extend((a - masked_gaussian(a, observed, sigma))[common] for sigma in SCALES)
    design = np.stack(columns, axis=1)
    scales = np.linalg.norm(design, axis=0)
    nonzero = scales > 1e-12 * scales.max()
    design = design[:, nonzero] / scales[nonzero]
    u, sv, _ = np.linalg.svd(design, full_matrices=False)
    return u[:, sv > 1e-10 * sv[0]]


def score_eye(pre, mean_change, post, predictions, observed, common):
    """Return one row per method with total and orthogonal target/error energies."""
    pre, mean_change, post = (np.asarray(x, dtype=np.float64) for x in (pre, mean_change, post))
    observed = np.asarray(observed, dtype=bool)
    common = np.asarray(common, dtype=bool)
    basis = smoothing_basis(pre, mean_change, observed, common)
    center = pre[common] + mean_change[common]
    x = np.column_stack([post[common] - center] +
                        [np.asarray(p, dtype=np.float64)[common] - center for p in predictions])
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite power within the common aperture')
    perp = x - basis @ (basis.T @ x)
    def energy(z):
        return np.square(z[:, 0]).sum(), np.square(z[:, 1:] - z[:, :1]).sum(axis=0)
    total, error = energy(x)
    residual, error_residual = energy(perp)
    return np.stack(np.broadcast_arrays(total, error, residual, error_residual), axis=-1), basis.shape[1]


def readouts(sums):
    """Last dimension holds total target, total error, residual target and residual error SSE."""
    target, error, residual, rest = np.moveaxis(sums, -1, 0)
    if np.any(target <= 0) or np.any(residual <= 0):
        raise ValueError('Undefined squared-error skill on a zero-energy fold')
    gain = target - error
    beyond = residual - rest
    return dict(skill=gain / target, remaining_skill=beyond / residual,
                smoothing_contribution=(gain - beyond) / target, remaining_contribution=beyond / target,
                energy_fraction=residual / target)


def summarize(folds, names, comparisons=()):
    """Joint patient bootstrap over the distinct patient IDs, including visits spanning folds."""
    if len(folds) != 3:
        raise ValueError('Use the three fixed patient folds')
    patients = sorted({p for ids, _ in folds for p in ids})
    index = {p:i for i,p in enumerate(patients)}
    n = len(patients)
    draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=BOOTSTRAP_DRAWS)
    data = np.zeros((3, n, len(names), 4))
    for f, (ids, energies) in enumerate(folds):
        if energies.shape != (len(ids), len(names), 4):
            raise ValueError('Eye counts and method order must be aligned')
        np.add.at(data[f], [index[p] for p in ids], energies)
    by_fold = readouts(data.sum(axis=1))
    boot = np.einsum('bp,fpmd->bfmd', draws, data, optimize=True)
    good = (boot[..., [0, 2]] > 0).all(axis=(1, 2, 3))
    if not good.any():
        raise ValueError('No resamples covered all folds')
    boot = readouts(boot[good])
    aggregates = {}
    for j, name in enumerate(names):
        record = {}
        for k, matrix in by_fold.items():
            values = matrix[:, j]
            low, high = np.quantile(boot[k][:, :, j].mean(axis=1), [.025, .975])
            record[k] = dict(mean=float(values.mean()), sd=float(values.std()), folds=values.tolist(),
                             ci95=[float(low), float(high)])
        aggregates[name] = record
    result = dict(aggregates=aggregates, unique_patients=n, valid_draws=int(good.sum()),
                  bootstrap_draws=BOOTSTRAP_DRAWS, bootstrap_seed=SEED)
    if comparisons:
        paired = {}
        for a, b in comparisons:
            j, k = names.index(a), names.index(b)
            values = by_fold['remaining_skill'][:, j] - by_fold['remaining_skill'][:, k]
            delta = boot['remaining_skill'][:, :, j] - boot['remaining_skill'][:, :, k]
            interval = np.quantile(delta.mean(axis=1), [.025, .975])
            paired[a + '-' + b] = dict(mean=float(values.mean()), folds=values.tolist(),
                                       ci95=interval.tolist(), favorable_folds=int((values > 0).sum()))
        result['paired_remaining_skill'] = paired
    return result
