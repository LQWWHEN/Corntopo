"""Check the mean endpoint, bidirectional coupling and public forecast paths."""
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cddpm'))
from model.fm_sia import fixed_sia_noise
from model.joint_function_flow import RANK
from predict import load_checkpoint, predict_case
from train import PIPELINE_VERSION, build_model, get_args, sample_batch


def test_affine_endpoint_and_prediction(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(68)
    args = get_args(['--excel_path', 'unused', '--data_root', 'unused', '--image_backbone', 'joint_function_flow',
                     '--affine_function_flow', '--conditions', 'pre_age_years', '--fusion_method', 'concat',
                     '--reconstruction_domain', 'valid', '--sample_steps', '5'])
    basis = torch.zeros(RANK, 128 * 128)
    basis[:, :RANK] = torch.eye(RANK)
    stats = dict(image={'scale': 1., 'minimum': 0.}, clinical=None, sia={'mean': [.2, .3], 'std': [.4, .6]},
                 function_flow={'rank': RANK, 'mean_change': torch.zeros(128, 128).tolist(), 'basis': basis.tolist(),
                                'coefficient_mean': [0.] * RANK, 'coefficient_std': [1.] * RANK})
    model = build_model(args, stats).eval()
    pre = torch.randn(2, 1, 128, 128)
    mask = torch.ones_like(pre)
    mask[..., 3:7, :3] = 0
    pre = pre * mask
    clinical = torch.rand(2, 1)
    batch = dict(input=pre, mask_pre=mask, label=[4, 7], condition=clinical)
    draw = fixed_sia_noise(batch['label'], 42, state_dim=RANK + 2)
    paired = [model.sample(pre, clinical=clinical, pre_mask=mask, noise=z) for z in (draw, -draw)]
    point = sample_batch(model, batch, args, 'cpu')
    for key in ('pred', 'sia_vector'):
        torch.testing.assert_close(point[key], (paired[0][key] + paired[1][key]) / 2, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(point['sia'], point['sia_vector'].norm(dim=1))
    assert not torch.allclose(point['sia'], (paired[0]['sia'] + paired[1]['sia']) / 2)
    assert not torch.equal(paired[0]['sia_vector'], paired[1]['sia_vector'])
    cond = model.encode_preoperative(pre, clinical, mask)
    t = torch.tensor([.2, .7])
    q_only, image_only = torch.zeros_like(draw), torch.zeros_like(draw)
    q_only[:, RANK:], image_only[:, :RANK] = draw[:, RANK:], draw[:, :RANK]
    bias = model.field(torch.zeros_like(draw), t, cond)
    assert torch.count_nonzero((model.field(q_only, t, cond) - bias)[:, :RANK]) > 0
    assert torch.count_nonzero((model.field(image_only, t, cond) - bias)[:, RANK:]) > 0
    loss = model(pre, pre + .1, torch.tensor([[.3, .2], [-.1, .2]]), clinical=clinical,
                 mask=mask, pre_mask=mask, t=t, noise=draw)['loss']
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())

    ckpt = tmp_path / 'selected.pth'
    try:
        torch.save(dict(pipeline_version=PIPELINE_VERSION, config=vars(args), stats=stats,
                        model=model.state_dict(), ema=None), ckpt)
        restored, config, stats, device = load_checkpoint(ckpt)
        input_path = tmp_path / 'pre.npy'
        np.save(input_path, pre[0, 0].masked_fill(~mask[0, 0].bool(), float('nan')).numpy())
        result, images = predict_case(restored, config, stats, device, input_path, clinical[0].tolist())
        np.testing.assert_allclose(images['post_prediction_raw'][mask[0, 0].bool().numpy()],
                                   point['pred'][0, 0][mask[0, 0].bool()].numpy(), atol=1e-6, rtol=1e-5)
        assert abs(result['pred_SIA_D'] - point['sia'][0].item()) < 1e-6
    finally:
        ckpt.unlink(missing_ok=True)
