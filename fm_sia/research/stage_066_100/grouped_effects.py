"""Contrasts for the three-factor study. Sign is positive when enabling helps."""
import itertools
import math

import numpy as np

from module_uncertainty import METRICS, DRAWS, SEED, _estimate, _index
from paired_modules import MAXIMIZE

FACTORS = 'ABC'
SENSE = np.asarray([1. if k in MAXIMIZE else -1. for k in METRICS])


def design(study):
    """Equal weights over remaining factors, never over a chosen sequence of additions."""
    cells = study['control_cells']
    if (set(cells) != {format(i, '03b') for i in range(8)}
            or len(set(cells.values())) != 8 or cells['111'] != study['parent']):
        raise ValueError('Expected the eight unique cells in the locked study')
    contrasts = {}
    for size in (1, 2, 3):
        for chosen in itertools.combinations(range(3), size):
            key = ''.join(FACTORS[i] for i in chosen)
            background = [i for i in range(3) if i not in chosen]
            weights = {}
            for bits, arm in sorted(cells.items()):
                sign = math.prod(1 if bits[i] == '1' else -1 for i in chosen)
                weights[arm] = sign / (2 ** len(background))
                if background:
                    suffix = ''.join(bits[i] for i in background)
                    contrasts.setdefault(key + '|' + suffix, {})[arm] = sign
            contrasts[key] = weights
    parent = study['parent']
    contrasts['full_vs_scaffold'] = {parent: 1, cells['000']: -1}
    contrasts['restrict_power_to_angle'] = {parent: 1, study['routing_probe']: -1}
    # Order within each nested 2x2 is 00, 10, 01, 11. Other factors are on.
    for group, names in study['nested'].items():
        if len(set(names)) != 4 or names[-1] != parent:
            raise ValueError('Expected four unique internal controls')
        base, first, second, both = names
        rows = {'first_alone': (-1, 1, 0, 0), 'second_alone': (-1, 0, 1, 0),
                'first_given_second': (0, 0, -1, 1), 'second_given_first': (0, -1, 0, 1),
                'interaction': (1, -1, -1, 1)}
        for name, weights in rows.items():
            contrasts['inside_' + group + '_' + name] = {
                arm: weight for arm, weight in zip(names, weights) if weight}
    return contrasts


def analyze(folds, names, study, *, draws=DRAWS):
    """Paired patient bootstrap. Resample both ends of the matching statistic together."""
    contrasts = design(study)
    hypotheses = {(k + '|11', m) for k, metrics in study['main_effects'].items() for m in metrics}
    if len(hypotheses) != study['family_size'] or len(folds) != 3:
        raise ValueError('The locked family and all folds are required')
    return paired_contrasts(folds, names, contrasts, hypotheses=hypotheses, draws=draws)


def paired_contrasts(folds, names, contrasts, *, hypotheses=(), draws=DRAWS):
    """Use identical patient draws for every cell. Exploratory contrasts have no primary family."""
    if len(folds) != 3:
        raise ValueError('Three folds are required')
    if len(set(names)) != len(names) or set(names) != set().union(*contrasts.values()):
        raise ValueError('Unregistered or missing control')
    if any(sum(w.values()) for w in contrasts.values()):
        raise ValueError('Nonzero contrast sum')
    people = sorted({p for patients, *_ in folds for p in patients})
    n = len(people)
    indexed = _index(folds, names, {p: i for i, p in enumerate(people)})
    observed = np.stack([_estimate(row, np.ones((1, n)))[0] for row in indexed])
    weights = np.asarray([[w.get(name, 0.) for name in names] for w in contrasts.values()])
    difference = (weights @ observed) * SENSE
    rng = np.random.default_rng(SEED)
    estimates = np.empty((draws, len(names), len(METRICS)))
    for start in range(0, draws, 256):
        dest = estimates[start:start+256]
        counts = rng.multinomial(n, np.full(n, 1/n), len(dest)).astype(float)
        dest[:] = sum(_estimate(row, counts) for row in indexed) / len(indexed)
    if not np.isfinite(estimates).all():
        raise ValueError('Undefined bootstrap estimate')
    tail = .025 / max(1, len(hypotheses))
    results = {k: {} for k in contrasts}
    for j, metric in enumerate(METRICS):
        samples = estimates[:, :, j] @ weights.T * SENSE[j]
        limits = np.quantile(samples, [.025, .975, tail, 1-tail], axis=0)
        for i, key in enumerate(contrasts):
            values = difference[:, i, j]
            entry = dict(mean=float(values.mean()), folds=values.tolist(), ci=limits[:2, i].tolist())
            if (key, metric) in hypotheses:
                entry['adjusted'] = limits[2:, i].tolist()
            results[key][metric] = entry
    return dict(draws=draws, seed=SEED, patients=n, primary_count=len(hypotheses), tail=tail,
                weights=contrasts, effects=results,
                models={name: {k: observed[:, i, j].tolist() for j, k in enumerate(METRICS)}
                        for i, name in enumerate(names)})
