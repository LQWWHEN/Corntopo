"""Mask, high-pass identity and paired resampling with an analytic smoothing null."""

import numpy as np

try:
    from .filtered_projection import score_highpass
    from .paired_metrics import masked_gaussian, paired_statistics
    from .smooth_subspace import summarize
except ImportError:
    from filtered_projection import score_highpass
    from paired_metrics import masked_gaussian, paired_statistics
    from smooth_subspace import summarize


def test_filter_then_project():
    x, y = np.indices((37, 35))
    pre = 43. + .8 * np.cos(.51 * x) + .07 * np.sin(x * y * .013)
    mean = .3 * np.cos(y * .41) + .1 * np.cos(x * y)
    observed = (x - 18) ** 2 + (y - 17) ** 2 < 245
    common = observed & (x + y > 20) & ((x != 12) | (y < 21))
    pre[~observed] = np.nan
    smooth = masked_gaussian(pre, observed, 2.) + mean
    base = pre + mean
    detail = .05 * (-1.) ** (x + y)
    target = base + detail + .2 * (smooth - base)
    target[~common] = np.nan
    estimates = [base, smooth, pre, base + detail, target]
    e, rank = score_highpass(pre, mean, target, estimates, observed, common)
    assert 0 < rank <= 8
    np.testing.assert_allclose(e[:3, 2], e[:3, 3], atol=1e-11)
    np.testing.assert_allclose(e[3:, 3], 0., atol=1e-11)
    assert e[3, 1] > 0 and e[4, 1] == 0
    expected = [paired_statistics(img, target, pre, mean, common)['highpass_error_ss'] for img in estimates]
    np.testing.assert_allclose(e[:, 1], expected, atol=1e-11)
    rows = [('a', 'b'), ('b', 'c'), ('a', 'c')]
    folds = [(ids, np.stack([e, 2 * e])) for ids in rows]
    names = ['reference', 'blur', 'copy', 'detail', 'observed']
    d = summarize(folds, names, [('detail', 'blur'), ('copy', 'reference')])
    np.testing.assert_allclose(d['paired_remaining_skill']['detail-blur']['ci95'], [1., 1.])
    np.testing.assert_allclose(d['paired_remaining_skill']['copy-reference']['ci95'], 0., atol=1e-10)
    assert d['unique_patients'] == 3
