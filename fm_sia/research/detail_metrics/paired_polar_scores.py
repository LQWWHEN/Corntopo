"""Absolute SIA and between-patient differences, resampled by patient across matched folds."""

import numpy as np

from patient_ridge_scores import eye_rows, reduce_totals

ANCHOR = '084_4'
TRIAL = '093'
SEED = 93
DRAWS = 2000
PRIMARY = ('pair_radius_MAE', 'pair_axis_MAE_deg')
CLINICAL = ('SIA_MAE', 'Axis_ge_0p1D_MAE_deg')


def pair_values(prediction, target, left, right):
    """Measure differences of signed radial and doubled-phase errors before taking absolute values."""
    r = np.linalg.norm(prediction, axis=1)
    t = np.linalg.norm(target, axis=1)
    e = r - t
    phase = np.arctan2(prediction[:, 1], prediction[:, 0]) - np.arctan2(target[:, 1], target[:, 0])
    d = phase[left] - phase[right]
    angle = np.abs(np.arctan2(np.sin(d), np.cos(d)))
    angle[(r[left] <= 1e-8) | (r[right] <= 1e-8)] = np.pi
    stable = (t[left] >= .1) & (t[right] >= .1)
    return np.column_stack((np.abs(e[left] - e[right]), np.degrees(angle)*.5*stable,
                            (1 - np.cos(angle))*stable))


def score_fold(groups, target, predictions, multiplicity):
    """A repeated patient supplies repeated edges to other patients only."""
    groups = np.asarray(groups)
    if groups.shape != (len(target),):
        raise ValueError('One group per eye is required')
    rows = np.stack([eye_rows(p, target) for p in predictions], axis=1)
    weights = multiplicity[:, groups]
    totals = np.einsum('be,emd->bmd', weights, rows, optimize=True)
    scores = reduce_totals(totals)
    i, j = np.triu_indices(len(groups), 1)
    cross = groups[i] != groups[j]
    i, j = i[cross], j[cross]
    stable = np.linalg.norm(target, axis=1) >= .1
    both = stable[i] & stable[j]
    edge_weight = weights[:, i] * weights[:, j]
    count = edge_weight.sum(1, keepdims=True)
    valid = edge_weight[:, both].sum(1, keepdims=True)
    if np.any(valid == 0):
        raise ValueError('No cross-patient stable-axis pairs')
    pairs = np.stack([pair_values(p, target, i, j) for p in predictions], axis=1)
    sums = np.einsum('be,emd->bmd', edge_weight, pairs, optimize=True)
    scores.update(pair_radius_MAE=sums[:, :, 0] / count, pair_axis_MAE_deg=sums[:, :, 1] / valid,
                  pair_axis_cosine_loss=sums[:, :, 2] / valid)
    return scores, dict(radial_pairs=int(count[0, 0]), stable_pairs=int(valid[0, 0]))


def summarize(folds, names):
    """The first row is the unweighted estimate. Resample whole patients with common draws."""
    if len(folds) != 3 or not {ANCHOR, TRIAL} <= set(names) or len(set(names)) != len(names):
        raise ValueError('Expected three paired folds with the registered anchor and initial trial')
    patients = sorted({p for groups, _, _ in folds for p in groups})
    position = {p:i for i,p in enumerate(patients)}
    n = len(patients)
    rng = np.random.default_rng(SEED)
    weights = np.vstack((np.ones(n), rng.multinomial(n, np.full(n, 1/n), size=DRAWS)))
    results, counts = [], []
    for groups, truth, predicted in folds:
        if set(predicted) != set(names):
            raise ValueError('Missing matched predictions')
        scores, edges = score_fold([position[p] for p in groups], truth, [predicted[k] for k in names], weights)
        results.append(scores)
        counts.append(edges)

    def summary(values):
        raw = values[0]
        low, high = np.quantile(values[1:].mean(1), [.025, .975])
        return dict(mean=float(raw.mean()), sd=float(raw.std()), folds=raw.tolist(), ci95=[float(low), float(high)])

    def supported(gain):
        return gain['ci95'][0] > 0 and sum(d > 0 for d in gain['folds']) >= 2

    combined = {key:np.stack([fold[key] for fold in results], axis=1) for key in results[0]}
    records = {m:{k:summary(values[:, :, i]) for k, values in combined.items()} for i,m in enumerate(names)}
    parent, trial = names.index(ANCHOR), names.index(TRIAL)
    gains = {}
    for key in PRIMARY + CLINICAL + ('pair_axis_cosine_loss', 'Vector_RMSE', 'centered_gain'):
        sign = -1 if key == 'centered_gain' else 1
        values = combined[key]
        gains[key] = summary(sign * (values[:, :, parent] - values[:, :, trial]))
    relative = [supported(gains[key]) for key in PRIMARY]
    transfer = [rel and gains[key]['mean'] > 0 for rel,key in zip(relative, CLINICAL)]
    return dict(aggregates=records, gains=gains, patients=n, edges=counts, seed=SEED, bootstrap_draws=DRAWS,
                relative_supported=relative, absolute_also_improved=transfer)
