"""Verify the selected-prediction control without fitting a model."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_saved_validation import digest, score_exchange_control


def test_off_readout_tracks_labels_support_and_hashes(tmp_path):
    raw = tmp_path / 'raw/FRONT'
    raw.mkdir(parents=True)
    args = SimpleNamespace(data_root=tmp_path, image_size=32, invalid_zero=True)
    fold = dict(val=[2, 9], test=[7])
    norm = dict(minimum=40., scale=10.)
    ref = np.zeros((32, 32))
    rows = []
    pixels = 0
    for i, label in enumerate([9, 2]):
        pre = np.full((32, 32), 41. + i, dtype=np.float32)
        pre[:3, :5] = 0.
        target = pre + .5
        target[:, -2:] = 0.
        pixels += np.count_nonzero((pre > 0) & (target > 0))
        np.save(raw / f'{label}_pre.npy', pre)
        np.save(raw / f'{label}_post.npy', target)
        prediction = np.where(pre > 0, pre + .25, np.nan)
        prediction[:, -2:] = -12.
        path = tmp_path / f'{i:06d}_no_exchange_raw.npy'
        np.save(path, prediction)
        rows.append(dict(label_index=label, sample_index=i, no_exchange_sha256=digest(path)))
    pd.DataFrame(rows).to_csv(tmp_path / 'predictions.csv', index=False)
    fields = (tmp_path, fold, args, 'validation', ref, norm, pixels)
    result = score_exchange_control(*fields)
    assert result['images'] == 2 and result['valid_pixels'] == pixels
    m = result['metrics']
    np.testing.assert_allclose([m['MAE'], m['RMSE'], m['residual_skill']], [.025, .025, .75], atol=1e-7)
    np.testing.assert_allclose(m['highpass_rmse_D'], 0., atol=1e-10)
    with pytest.raises(ValueError, match='not aligned'):
        score_exchange_control(tmp_path, fold, args, 'test', ref, norm, pixels)
    np.save(path, prediction + .125)
    with pytest.raises(ValueError, match='digest'):
        score_exchange_control(*fields)
