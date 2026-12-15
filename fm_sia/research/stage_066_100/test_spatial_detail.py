"""Numerical checks for the descriptive regional analysis, without a trained model."""

from pathlib import Path
import sys

import numpy as np
from skimage.metrics import structural_similarity

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spatial_detail import aggregate, center_indices, error_map, radial_masks, spatial_scores


def test_rings_and_ssim_support():
    masks = radial_masks()
    assert (masks['central'] & masks['middle']).sum() == 0
    assert np.all(np.stack(list(masks.values())[1:]).sum(0) == 1)
    assert masks['central'][64, 84] and masks['middle'][24, 64] and masks['outer'][64, 105]
    image = np.random.default_rng(1).uniform(.1, .9, (128,128)).astype(np.float32)
    full = masks['all']
    method = {'P+M': image+.03, 'half': image+.015}
    scores, cells, counts = spatial_scores(image, method, full, 10., masks)
    totals = aggregate([scores], 10.)
    for key in masks:
        row = totals['half'][key]
        assert abs(row['residual_skill']-.75) < 2e-6 and abs(row['MAE_D']-.15) < 1e-6
    expected = structural_similarity(image, method['half'], data_range=1., win_size=7)
    assert abs(totals['half']['all']['SSIM']-expected) < 1e-6
    assert sum(totals['half'][k]['pixels'] for k in list(masks)[1:])==full.size
    assert error_map([cells]*29, [counts]*29)['half'][8][8] is None
    np.testing.assert_allclose(error_map([cells]*30, [counts]*30)['half'], 150., atol=.001)


def test_holes_and_centers():
    masks = radial_masks()
    y = np.full((128,128), .5, dtype=np.float32)
    valid = masks['all'].copy()
    _, complete = center_indices(valid)
    assert complete
    valid[47:60, 36:51] = False
    indices, complete = center_indices(valid)
    assert not complete and valid[indices].all()
    p = np.where(valid, y, np.nan)
    scores, _, counts = spatial_scores(y, {'P+M': y+.1, 'masked': p},valid,10.,masks)
    measured = aggregate([scores],10.)['masked']['all']
    assert counts.sum()==valid.sum() and measured['RMSE']==0. and measured['SSIM']==1.
    assert measured['residual_skill']==1.


if __name__=='__main__':
    test_rings_and_ssim_support()
    test_holes_and_centers()
    print('REGIONS_PASS')
