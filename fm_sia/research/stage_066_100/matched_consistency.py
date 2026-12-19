"""Matched, fold-aware direction counts for the fixed post-100 module comparisons."""
import numpy as np

from module_uncertainty import DRAWS, METRICS, SEED, _estimate, _index
from paired_modules import MAXIMIZE


def matched_contrasts(original, supplement):
    """Use a shared comparator once per parent, with each parent's own reference."""
    controls = [a for a in original['controls'] if a['scope'] == 'retrain']
    controls += supplement['controls'] + supplement['shared_contrasts']
    modules = supplement['paired_modules']
    parents = {a['parent'] for a in controls}
    pairs, outcomes, result = set(), {}, {}
    for control in controls:
        module = control['module']
        if module == 'without_direct_power':
            module = 'without_power'
        if module not in modules:
            continue
        name, parent, metric = (control[k] for k in ('id', 'parent', 'primary'))
        if name in result or (parent, module) in pairs:
            raise ValueError('Duplicated control or parent intervention')
        if outcomes.setdefault(module, metric) != metric or metric not in METRICS:
            raise ValueError('Different endpoints for a shared intervention')
        result[name] = parent, metric
        pairs.add((parent, module))
    if not pairs or pairs != {(p, m) for p in parents for m in modules}:
        raise ValueError('Incomplete parent-by-module comparison')
    return result


def exclude_patients(folds, excluded):
    """Remove whole patients from test and from both sides of every assigned pair."""
    excluded = set(excluded)
    trimmed = []
    for people, observations, pairs, wins in folds:
        keep = np.array([p not in excluded for p in people], dtype=bool)
        both = np.array([a not in excluded and b not in excluded for a, b in pairs], dtype=bool)
        if not both.any():
            raise ValueError('No eligible pair remains')
        trimmed.append(([p for p in people if p not in excluded], np.asarray(observations)[keep],
                        [pair for pair, ok in zip(pairs, both) if ok], np.asarray(wins)[both]))
    return trimmed


def direction_flags(differences, metrics):
    """Input axes are fold, optional batch dimensions, contrast. Scores are reversed."""
    delta = np.asarray(differences, dtype=float)
    if delta.ndim < 2 or delta.shape[0] != 3 or delta.shape[-1] != len(metrics) or not np.isfinite(delta).all():
        raise ValueError('Expected three finite folds per contrast')
    if any(k not in METRICS for k in metrics):
        raise ValueError('Unknown outcome')
    sign = np.array([-1 if k in MAXIMIZE else 1 for k in metrics])
    benefit = delta * sign
    positive = benefit.mean(0) > 0
    folds = (benefit > 0).sum(0)
    return dict(mean=positive, majority=positive & (folds >= 2), unanimous=folds == 3)


def shared_counts(folds, names, contrasts, *, draws=DRAWS):
    """Resample each patient once per draw, jointly for all folds, comparisons and parents.

    Pass one partition at a time. Use matched_contrasts to obtain the complete panel.
    Intervals are on control minus full, while counts reflect benefit to the full model.
    """
    if len(folds) != 3 or not contrasts or len(names) != len(set(names)) or draws < 1:
        raise ValueError('Expected three folds and a labeled panel')
    patients = sorted({p for row in folds for p in row[0]})
    n = len(patients)
    rows = _index(folds, names, {p: i for i, p in enumerate(patients)})
    ids = list(contrasts)
    parents = sorted({p for p, _ in contrasts.values()})
    metrics = [k for _, k in contrasts.values()]
    a = [names.index(c) for c in ids]
    b = [names.index(p) for p, _ in contrasts.values()]
    m = [METRICS.index(k) for k in metrics]
    masks = np.array([[p == parent for p, _ in contrasts.values()] for parent in parents], int)
    if len(parents) < 2 or len(set(masks.sum(1))) != 1 or any(i == j for i, j in zip(a, b)):
        raise ValueError('Expected balanced interventions on distinct parents')
    rng = np.random.default_rng(SEED)
    samples = np.empty((draws + 1, len(a)))
    counts = np.empty((draws + 1, len(parents)), int)
    # Row zero evaluates the original cohort with unit multiplicities.
    start = 0
    while start <= draws:
        batch = min(256, draws + 1 - start) if start else 1
        weights = (rng.multinomial(n, np.full(n, 1/n), size=batch).astype(float) if start
                   else np.ones((1, n)))
        scores = np.stack([_estimate(row, weights) for row in rows], axis=0)
        diff = scores[:, :, a, m] - scores[:, :, b, m]
        samples[start:start+batch] = diff.mean(0)
        good = direction_flags(diff, metrics)['majority']
        counts[start:start+batch] = good.astype(int) @ masks.T
        start += batch
    tail = .025 / len(a)
    q = np.quantile(samples[1:], [tail, 1-tail], axis=0)
    results = {}
    for i, p in enumerate(parents):
        v = counts[1:, i]
        others = np.delete(counts[1:], i, axis=1).max(1)
        results[p] = dict(
            point=int(counts[0, i]), histogram=np.bincount(v, minlength=int(masks[i].sum())+1).tolist(),
            range95=np.quantile(v, [.025, .975], method='nearest').tolist(),
            unique_first=float(np.mean(v > others)), shared_first=float(np.mean(v == others)),
            margin={o: np.quantile(v-counts[1:, j], [.025, .5, .975], method='nearest').tolist()
                    for j, o in enumerate(parents) if j != i})
    return dict(patients=n, draws=draws, tail=tail, results=results,
                estimates={k: float(samples[0, i]) for i, k in enumerate(ids)},
                adjusted={k: q[:, i].tolist() for i, k in enumerate(ids)})
