"""Synthetic algebra and resampling check. No images, training or clinical records."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from grouped_effects import analyze, design


def test_interactions():
    study = json.loads((ROOT/'grouped.json').read_bytes())
    weights = design(study)
    names = sorted(set().union(*weights.values()))
    assert len(names) == 15 and all(sum(w.values()) == 0 for w in weights.values())
    # MAE decreases by 2A + 3B + 4C + 5AB + 6ABC. The two-way AB
    # interaction is 5 with C off and 11 with C on.
    value = {}
    for bits, name in study['control_cells'].items():
        a, b, c = map(int, bits)
        value[name] = 30 - (2*a + 3*b + 4*c + 5*a*b + 6*a*b*c)
    assert weights['A|11'] == {'100_4': 1, '100_G01': -1}
    assert weights['B|11'] == {'100_4': 1, '100_G02': -1}
    assert weights['C|11'] == {'100_4': 1, '100_G03': -1}
    folds = []
    for f in range(3):
        people = list(range(f*10, f*10 + 10))
        row = [[1, value.get(n, 30), 2, .9, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 2] for n in names]
        pairs = [(p, q) for p in people for q in people if p < q]
        folds.append((people, [row]*10, pairs, np.ones((len(pairs), len(names)))))
    result = analyze(folds, names, study, draws=24)
    for key, expected in {'A': 6, 'A|11': 13, 'A|00': 2, 'AB|0': 5, 'AB|1': 11,
                          'AB': 8, 'ABC': 6, 'full_vs_scaffold': 20}.items():
        e = result['effects'][key]['MAE']
        np.testing.assert_allclose([e['mean'], *e['folds'], *e['ci']], expected)
    assert sum('adjusted' in d for row in result['effects'].values() for d in row.values()) == 4
    assert 'adjusted' in result['effects']['C|11']['MAE']
    assert result['effects']['A']['adjusted_accuracy']['mean'] == 0
