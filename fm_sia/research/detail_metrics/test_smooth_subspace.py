"""Analytic controls for the fixed-smoothing projection diagnostic."""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_metrics import masked_gaussian
from smooth_subspace import score_eye, readouts, summarize


def test_filter_identity_and_held_pattern():
    y, x = np.mgrid[-18:19, -18:19]
    pre = np.cos(.4 * x) + .03 * y
    mean = .2 * np.sin(.6 * y)
    seen = (x*x + y*y < 17**2) & ((x + 2*y) != 1)
    valid = seen & (y < 13)
    blur = masked_gaussian(pre, seen, sigma=2.)
    target = pre + mean + .25*np.cos(x + 2*y)
    methods = [pre + mean, pre, blur + mean, .6*pre + 1.4*mean + .25*blur + 2,
               target, 2*(pre + mean)-target]
    scores, rank = score_eye(pre, mean, target, methods, seen, valid)
    result = readouts(scores)
    assert rank <= 9
    np.testing.assert_allclose(result['remaining_skill'], [0., 0., 0., 0., 1., -3.], atol=1e-10)
    np.testing.assert_allclose(result['skill'], result['smoothing_contribution']+result['remaining_contribution'])
    folds = [([0, 0, 1], np.stack([scores, scores, scores])) for _ in range(3)]
    panel = summarize(folds, list('abcdef'))
    assert panel['unique_patients'] == 2 and panel['valid_draws'] == 2000
    assert panel['aggregates']['e']['remaining_skill']['ci95'] == [1., 1.]
    _, rank = score_eye(np.full_like(pre, 42.), 0*mean, target, methods, seen, valid)
    assert rank == 1
