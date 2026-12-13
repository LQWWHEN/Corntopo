"""Targeted checks for the patient-split regression control."""

import json
from pathlib import Path
import sys

import numpy as np
from sklearn.tree import DecisionTreeRegressor

SOURCE = Path(__file__).resolve().parents[1] / 'research' / 'individual_controls'
sys.path.insert(0, str(SOURCE))
import patient_forest as forest


def protocol():
    spec = json.loads((SOURCE / 'patient_forest_protocol.json').read_bytes())
    return dict(spec, min_leaf_patients=3, min_donor_patients=2, tree_count=4)


def test_mask_and_direction():
    y, x = np.indices((128, 128))
    basis = np.sin(2 * np.arctan2(64 - y, x - 64))
    field = np.stack([basis, -basis, 1. + np.zeros_like(basis)])
    mask = np.ones_like(field, bool)
    mask[2, :64, 64:] = False
    field[~mask] = np.nan
    cov, power = forest.moments(field, mask, protocol())
    assert np.all(power[0, 4::5] > .4) and np.all(power[1, 4::5] < -.4)
    np.testing.assert_array_equal(cov[0], cov[1])
    assert np.all(cov[2, ::5] < .8)
    np.testing.assert_allclose(power[2].reshape(-1, 5)[:, 1:], 0., atol=1e-12)


def test_patient_honesty_and_route():
    spec = dict(protocol(), tree_count=1)
    patients = np.repeat(np.arange(40), 2)
    rng = np.random.default_rng(14)
    x = rng.normal(size=(len(patients), 4))
    target = (x[:, :1].copy(),)
    draw = np.random.default_rng(73)
    grow, donors = forest.patient_draw(patients, draw)
    assert len(np.unique(patients[grow])) == len(grow)
    assert not np.intersect1d(patients[grow], patients[donors]).size
    fitted = forest.fit_forest(x, patients, target, spec, 73)
    target[0][donors] += 1e4
    alternate = forest.fit_forest(x, patients, target, spec, 73)
    for name in fitted:
        np.testing.assert_array_equal(fitted[name], alternate[name])
    tree = DecisionTreeRegressor(min_samples_leaf=3, random_state=int(draw.integers(2 ** 31)))
    tree.fit(x[grow], forest.split_targets(target, grow))
    query = rng.normal(size=(29, 4))
    weights = forest.kernel(fitted, query)
    for row, leaf in enumerate(tree.apply(query)):
        np.testing.assert_allclose(weights[row], fitted['weights'][int(fitted['nodes'][leaf, 4])])
        per_patient = weights[row].reshape(-1, 2).sum(1)
        size = np.count_nonzero(per_patient)
        assert size >= 2
        np.testing.assert_allclose(per_patient[per_patient > 0], 1. / size)
    assert not weights[:, np.isin(patients, patients[grow])].any()


def test_reloaded_predictions_and_pixel_coverage(tmp_path):
    spec = protocol()
    rng = np.random.default_rng(53)
    patient = np.repeat(np.arange(24), 2)
    n = len(patient)
    pre = rng.uniform(.1, .5, (n, 128, 128))
    valid = np.ones_like(pre, bool)
    post = pre + .08
    paired = valid.copy()
    paired[::2, :30] = False
    paired[:, 0] = False
    post[~paired] = np.nan
    train = forest.Inputs(pre, valid, rng.normal(size=(n, 4)))
    q = np.tile([.3, -.4], (n, 1))
    state = forest.fit(train, post, paired, q, patient, spec, 1)
    query = forest.Inputs(pre[:2], valid[:2], train.clinical[:2])
    path = tmp_path / 'synthetic.npz'
    np.savez(path, **state)
    try:
        with np.load(path, allow_pickle=False) as archive:
            loaded, _ = forest.predict(query, dict(archive), spec)
    finally:
        path.unlink()
    actual, audit = forest.predict(query, state, spec)
    for arm in spec['arms']:
        np.testing.assert_array_equal(loaded[arm][0], actual[arm][0])
        np.testing.assert_allclose(actual[arm][0][:, 1:], pre[:2, 1:] + .08, atol=1e-7)
        np.testing.assert_allclose(actual[arm][0][:, 0], pre[:2, 0], atol=1e-7)
        np.testing.assert_allclose(actual[arm][1], q[:2])
        assert audit[arm]['reference_pixels'] >= 256
    w = np.array([[.5, 0., .5], [.75, .15, .1]])
    np.testing.assert_allclose(forest.weighted_median(np.array([2., 3., 4.]), w), [3., 2.])


def test_equal_effective_eyes():
    probabilities = dict(PM=np.full((2, 4), .25),
                         a=np.array([[0., .5, .5, 0.], [.25, .25, .25, .25]]),
                         b=np.array([[.4, .1, .2, .3], [.5, 0., .5, 0.]]))
    adjusted = forest.equalize_effective_eyes(probabilities)
    for name in ('a', 'b'):
        assert np.all(adjusted[name] >= 0)
        np.testing.assert_allclose(adjusted[name].sum(1), 1.)
        np.testing.assert_allclose(adjusted[name][1], probabilities['PM'][1])
    np.testing.assert_allclose(adjusted['b'][0], probabilities['b'][0])
    np.testing.assert_allclose(np.linalg.norm(adjusted['a'], axis=1),
                               np.linalg.norm(adjusted['b'], axis=1))
