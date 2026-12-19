"""A completed power field and its original scan support have different roles."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_stage100_controls import arguments, train
from dataloader import CornealTopoDataset
from model.split_kernel import moments, quadrature


@torch.no_grad()
def test_only_original_preoperative_coverage_changes(tmp_path):
    args = arguments(['--meridian_residual', '--module_control', 'observed_pre_coverage'])
    x, y = np.indices((128, 128)) - 64
    disk = x*x + y*y <= 45*45
    observed = disk & (x < 24)
    data = np.where(disk, .5 + x/200 + y*y/10000, np.nan).astype(np.float32)
    for d in ('raw', 'observed'):
        (tmp_path/d/'FRONT').mkdir(parents=True)
    for t in ('pre', 'post'):
        np.save(tmp_path/'raw/FRONT'/f'7_{t}.npy', data)
    # No postoperative observation mask exists in this synthetic dataset.
    np.save(tmp_path/'observed/FRONT/7_pre.npy', observed)
    frame = pd.DataFrame([dict(label_index=7, **{k: .3 for k in [*args.conditions, *args.sia_columns]})])
    item = CornealTopoDataset(args, None, tmp_path, dataframe=frame, normalize=False, image_size=128)[0]
    assert torch.equal(item['input'][:1], item['target'])
    assert torch.equal(item['input'][1].bool(), torch.from_numpy(observed))
    assert torch.equal(item['mask_pre'], item['mask_post']) and item['mask_pre'].sum() == 6361
    pre, mask, clinical = [item[k][None] for k in ('input', 'mask_pre', 'condition')]
    g = quadrature()
    full = moments(pre[:, :1], mask, clinical, g)
    sparse = moments(pre[:, :1], pre[:, 1:], clinical, g)
    restored = moments(pre[:, :1], mask, clinical, g, coverage=pre[:, 1:])
    assert torch.equal(restored[:, :19], sparse[:, :19])
    assert torch.equal(restored[:, 19:], full[:, 19:])
    assert not torch.equal(restored[:, 4:19], full[:, 4:19])
    assert not torch.equal(restored[:, 19:], sparse[:, 19:])
    stats = dict(image=dict(scale=9.,mean_change=torch.full((128,128),.02).tolist()),
                 sia=dict(mean=[0.,0.],std=[1.,1.],polar_median_magnitude=.35,polar_initial_phase=.2),
                 split_kernel=dict(center=[0.]*34,scale=[1.]*34))
    torch.set_num_threads(1)
    train.seed_everything(100, strict=True)
    m = train.build_model(args, stats).eval()
    assert torch.equal(m.inputs(pre, mask, clinical), restored)
    m.training_support = torch.randn(12,34).double(), torch.randn(12,2).double()
    m.compile_support()
    out = m.sample(pre, clinical, pre_mask=mask)
    assert out['pred'].shape == mask.shape and torch.isfinite(out['sia_vector']).all()
    # At initialization the feature bridge has zero gain and shift. The
    # original support never reaches the backbone as a second image.
    other = m.sample(torch.cat([pre[:, :1], mask], dim=1), clinical, pre_mask=mask)
    assert torch.equal(out['pred'], other['pred'])
