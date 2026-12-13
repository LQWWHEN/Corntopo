"""Coordinate, support and frozen-prediction tests for the PRE-only registration controls."""

import json
from pathlib import Path
import sys

import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / 'research' / 'individual_controls'
sys.path.insert(0, str(SOURCE))
import limbal_frame as atlas

SPEC = json.loads((SOURCE / 'limbal_frame_protocol.json').read_bytes())


def test_geometry_and_analytic_moments():
    disk, xy = atlas.sampling_grid((128, 128), SPEC)
    np.testing.assert_allclose(xy[np.flatnonzero((np.argwhere(disk) == [61, 66]).all(1))[0]], [.2, .3])
    assert not disk[0, 0] and disk[64, 109] and not disk[64, 110]
    x, y = xy.T
    field = 2 * x * y
    all_valid = np.ones(len(xy), dtype=bool)
    support, signal = atlas.moment_pair(xy, field, all_valid, SPEC)
    np.testing.assert_allclose(support.reshape(-1, 5), np.tile([1, 0, 0, 0, 0], (3, 1)), atol=1e-12)
    assert (signal[4::5] > 0).all()
    moved = xy * 1.1 + [.2, -.3]
    restored = (moved - [.2, -.3]) * (12. / 13.2)
    np.testing.assert_allclose(atlas.moment_pair(restored, field, all_valid, SPEC),
                               (support, signal), atol=1e-12)
    _, constant = atlas.moment_pair(moved, np.where(y > 0, 3., np.nan), y > 0, SPEC)
    np.testing.assert_allclose(constant.reshape(-1, 5), np.tile([3, 0, 0, 0, 0], (3, 1)), atol=1e-12)


def test_missing_and_matched_diameter():
    rng = np.random.default_rng(123)
    images = rng.normal(size=(4, 128, 128))
    geom = np.array([[.4, -.6, 12.], [0., 0., 13.], [0., np.nan, 11.], [1., 1., 0.]])
    examples = atlas.Inputs(images, images > -.6, np.ones((4, 4)), geom)
    blocks, valid = atlas.features(examples, 12., SPEC)
    np.testing.assert_array_equal(valid, [True, True, False, False])
    for group in ('power_', 'support_'):
        a, b, c = [blocks[group + frame] for frame in ('native', 'xy', 'size')]
        np.testing.assert_array_equal(a[:, :8], c[:, :8])
        np.testing.assert_array_equal(a[1:], b[1:])
        np.testing.assert_array_equal(b[[0, 2, 3]], c[[0, 2, 3]])
        assert not np.allclose(b[1], c[1]) and not np.allclose(a[0], b[0])


def test_restore_and_native_reference(tmp_path):
    rng = np.random.default_rng(1003)
    protocol = dict(SPEC, vertex=[9, 9])
    pre = rng.random((21, 18, 18)).astype(np.float32)
    mask = rng.random(pre.shape) < .9
    post = pre + .02
    geometry = np.column_stack([rng.normal(0, .1, (21, 2)), np.linspace(10., 12., 21)])
    q = rng.normal(size=(21, 2))
    q[1] = 0.
    train = atlas.Inputs(pre, mask, rng.random((21, 4)), geometry)
    state = atlas.fit(train, post, mask, q, protocol)
    assert state['diameter'] == 11.
    baseline, _ = atlas.predict(train, state, protocol)
    np.savez(tmp_path / 'state.npz', **state)
    with np.load(tmp_path / 'state.npz', allow_pickle=False) as saved:
        restored, diagnostics = atlas.predict(train, dict(saved), protocol)
    assert list(restored) == SPEC['arms'] and diagnostics['complete'] == 21
    for name, (image, vector) in restored.items():
        np.testing.assert_array_equal(image, baseline[name][0])
        np.testing.assert_array_equal(vector, baseline[name][1])
        np.testing.assert_allclose(image[mask], post[mask], atol=1e-6)
        assert np.isfinite(vector).all() and not np.any(image[~mask])
