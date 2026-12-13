"""Check physical coordinates, joint change of chart, and the maintained prediction route."""

import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cddpm'))
import train
from case_context import CASE_FIELDS
from model.meridian_flow import MeridianGrid
from predict import load_checkpoint, predict_case


def stats_and_args(root):
    stats = dict(clinical=dict(mean=[50., 1., 44., 540.], std=[10., .4, 1., 25.]),
                 image=dict(minimum=40., scale=10., mean_change=np.full((128, 128), .01).tolist()),
                 sia=dict(mean=[.2, .3], std=[.5, .6], polar_median_magnitude=.5, polar_initial_phase=.4))
    flags = ['--model', 'fm_sia', '--data_root', str(root), '--excel_path', str(root/'book'),
             '--conditions', *CASE_FIELDS, '--sia_prediction', 'polar_direct', '--image_backbone', 'meridian_flow',
             '--mean_change_reference', '--image_loss_units', 'diopter', '--fusion_method', 'film',
             '--lambda_sia', '1', '--device', 'cpu', '--strict_determinism', '--invalid_zero']
    return stats, flags


def test_device_vertex_incomplete_support_and_oblique_meridian():
    torch.set_num_threads(1)
    grid = MeridianGrid()
    y, x = torch.meshgrid(64 - torch.arange(128), torch.arange(128) - 64, indexing='ij')
    assert grid.radius.reshape(128, 128)[64, 64] == 0
    ring = x.square() + y.square() == 25
    live = (ring & (x + 2*y > -6)).float().view(1, -1, 1)
    support = grid.support(live)
    constant = grid.moments(3. * live, support)
    assert constant[0, 0, 1, 0] == 3.
    assert constant[:, 1:].abs().max() < 2e-6
    # The ring of radius five pixels contains the upper-right (3, 4) direction.
    known = grid.support(ring.float().view(1, -1, 1))
    field = (2 * x * y / 25).view(1, -1, 1)
    z = grid.moments(field, known)
    assert z[0, 4, 1, 0] > 0
    coeff = torch.zeros_like(z)
    coeff[0, 4, 1, 0] = 1 / math.sqrt(2)
    values = grid.synthesize(coeff, known).reshape(128, 128)
    torch.testing.assert_close(values[60, 67], torch.tensor(.96))
    torch.testing.assert_close(values[68, 67], torch.tensor(-.96))
    assert values[~ring].abs().max() == 0


def test_passive_rotation_of_all_orders_and_both_outputs(tmp_path):
    torch.set_num_threads(1)
    train.seed_everything(87, strict=True)
    stats, flags = stats_and_args(tmp_path)
    model = train.build_model(train.get_args(flags), stats).eval()
    pre = torch.rand(2, 1, 128, 128)
    valid = torch.rand_like(pre) > .23
    clinical = torch.randn(2, 4)
    # Excite every trainable pathway, including the head initialized at the fold median.
    with torch.no_grad():
        model.sia_head.head[-1].weight.normal_(std=.05)
        state = torch.randn_like(pre).flatten(2).transpose(1, 2)
        time = torch.tensor([.25, .92])
        ref, support, cache, polar = model.prepare(pre, clinical, valid)
        v = model.unet(model.grid, state, time, support, cache)
        angle = math.radians(31)
        model.grid = MeridianGrid(chart_angle=angle)
        ref2, support2, cache2, polar2 = model.prepare(pre, clinical, valid)
        v2 = model.unet(model.grid, state, time, support2, cache2)
    c, s = math.cos(2 * angle), math.sin(2 * angle)
    rotation = torch.tensor([[c, -s], [s, c]])
    torch.testing.assert_close(ref, ref2)
    torch.testing.assert_close(v, v2, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(polar[1], polar2[1], atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(polar[0] @ rotation.T, polar2[0], atol=2e-5, rtol=1e-5)


def test_joint_update_and_saved_prediction(tmp_path):
    torch.set_num_threads(1)
    train.seed_everything(87, strict=True)
    root = tmp_path/'data'
    front = root/'raw/FRONT'
    front.mkdir(parents=True)
    y, x = np.mgrid[-70:71, -70:71]
    valid = x*x + y*y < 52**2
    for phase, jump in [('pre', 0.), ('post', .4)]:
        np.save(front/f'1_{phase}.npy', (44 + .01*x + .03*np.cos(y) + jump)*valid)
    values = [60., .7, 45., 530.]
    stats, flags = stats_and_args(root)
    args = train.get_args(flags)
    with pytest.raises(ValueError, match='Meridian flow'):
        train.get_args(flags + ['--sample_steps', '1'])
    df = pd.DataFrame([dict(label_index=1, delta_front_X=.4, delta_front_Y=.2, **dict(zip(CASE_FIELDS, values)))])
    dataset = train.make_dataset(args, df, [1], stats, training=True)
    batch = torch.utils.data.default_collate([dataset[0]])
    model, cpu = train.build_model(args, stats), torch.device('cpu')
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scores = train.train_one_epoch(model, [batch], optimizer, cpu, balancer=train.build_task_balancer(args, model, cpu))
    assert np.isfinite(scores['loss'])
    for part in (model.condition_encoder.global_maps, model.unet.source, model.unet.controller,
                 model.unet.local_gains, model.sia_head):
        assert any(optimizer.state[p].get('exp_avg', torch.zeros(1)).abs().sum() > 0 for p in part.parameters())
    model.eval()
    point = train.sample_batch(model, batch, args, cpu)
    alt = dict(batch, input=torch.where(batch['mask_pre'].bool(), batch['input'], torch.nan),
               target=torch.full_like(batch['target'], torch.nan), mask_post=torch.zeros_like(batch['mask_post']),
               sia_vector=torch.full((1, 2), torch.nan))
    again = train.sample_batch(model, alt, args, cpu)
    for key in ('pred', 'sia', 'sia_vector'):
        torch.testing.assert_close(point[key], again[key])
    torch.testing.assert_close(point['sia_vector'].norm(dim=-1), point['sia'])
    checkpoint = tmp_path/'selected.pth'
    try:
        torch.save(dict(pipeline_version=train.PIPELINE_VERSION, config=train.run_config(args),
                        model=model.state_dict(), stats=stats, ema=None), checkpoint)
        restored, config, saved, _ = load_checkpoint(checkpoint, 'cpu', cpu_threads=1)
    finally:
        checkpoint.unlink(missing_ok=True)
    summary, arrays = predict_case(restored, config, saved, cpu, front/'1_pre.npy', values)
    assert summary['point_ode_steps'] == 100
    expected = np.where(batch['mask_pre'][0, 0].numpy(), point['pred'][0, 0].numpy()*10+40, np.nan)
    np.testing.assert_allclose(arrays['post_prediction_raw'], expected, atol=2e-5)
    np.testing.assert_allclose(arrays['sia_vector_samples'][0], point['sia_vector'][0].numpy(), atol=2e-5)
