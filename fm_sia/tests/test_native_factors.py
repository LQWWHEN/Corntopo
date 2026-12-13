"""Verify which PRE columns change under the crossed ablation."""

import json
from pathlib import Path
import sys

import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / 'research' / 'individual_controls'
sys.path.insert(0, str(SOURCE))
import native_factors as model


def test_separating_geometry_values_availability_and_signal():
    protocol = json.loads((SOURCE / 'native_factors_protocol.json').read_bytes())
    assert protocol['reuse'] == model.REUSE
    rng = np.random.default_rng(779)
    field = rng.random((7, 128, 128))
    valid = field > .17
    geo = np.array([[.4, .7, 11.]] * len(field))
    geo[3, 1] = np.nan
    data = model.Inputs(field, valid, rng.normal(size=(7, 4)), geo)
    x, ok = model.designs(data, 12., protocol)
    assert len(x) == 7 and not ok[3]
    reference, _ = model.parent.features(data, 12., dict(protocol, arms=[
        'PM', 'support_native', 'power_native', 'support_xy', 'power_xy', 'support_size', 'power_size']))
    for level in ('support', 'power'):
        np.testing.assert_array_equal(x[level + '_none'][:, 4:], reference[level + '_native'][:, 8:])
    for level in ('clinical', 'support', 'power'):
        np.testing.assert_array_equal(np.delete(x[level + '_available'], 4, axis=1), x[level + '_none'])
        np.testing.assert_array_equal(x[level + '_available'][:, 4], ok)
    np.testing.assert_array_equal(x['clinical_measured'], reference['power_native'][:, :8])
    geo[1, 2] = 12.5
    y, _ = model.designs(data, 12., protocol)
    assert [k for k in x if not np.array_equal(x[k], y[k])] == ['clinical_measured']
