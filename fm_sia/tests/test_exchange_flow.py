"""Independent skew identity, transpose behavior, gradient and held-out readouts."""

import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cddpm'))
import train
from case_context import CASE_FIELDS
from model.curvature_flow import PowerStencils
from model.exchange_flow import ExchangeStencils
from predict import load_checkpoint, predict_case


def test_exchange_is_skew_and_prefix_matches_full_trajectory():
    torch.set_num_threads(1)
    torch.manual_seed(88)
    grid = ExchangeStencils().double()
    parent = PowerStencils().double()
    h, w = 9, 8
    eye = torch.eye(h * w, dtype=torch.float64)
    mask = torch.ones(1, 1, h, w, dtype=torch.float64)
    mask[..., 4, 3] = 0
    logits = torch.randn(1, 4, h, w, dtype=torch.float64, requires_grad=True)
    rates = grid.weights(logits, mask, 'exchange')
    damping, cross = rates
    torch.testing.assert_close(damping, parent.weights(logits, mask, 'pooled'))
    assert not cross[..., 4, 3].any() and not cross[..., 4, 2].any()
    assert not grid.weights(torch.ones_like(logits), mask, 'exchange')[1].any()
    assert torch.all(cross.abs() <= torch.sqrt(damping[:, ::2] * damping[:, 1::2]) + 1e-14)
    impulses = eye.reshape(-1, 1, h, w)
    base = parent.apply_rate(impulses, damping).flatten(1).T
    operator = grid.apply_rate(impulses, rates).flatten(1).T
    delta = operator - base
    assert delta.abs().max() > 1e-5
    torch.testing.assert_close(delta.T, -delta)
    torch.testing.assert_close(delta.sum(0), torch.zeros(h * w, dtype=eye.dtype))
    assert torch.linalg.matrix_norm(eye - operator / 100, 2) <= 1 + 1e-12
    x = torch.randn_like(mask) * mask
    transposed = grid.weights(logits[:, [1, 0, 3, 2]].transpose(-1, -2), mask.transpose(-1, -2), 'exchange')
    torch.testing.assert_close(grid.apply_rate(x, rates).transpose(-1, -2),
                               grid.apply_rate(x.transpose(-1, -2), transposed))
    velocity = x.flatten()
    current = torch.zeros_like(velocity)
    for step in range(1, 101):
        current = current + (velocity - operator @ current) / 100
        if step in (1, 7, 56, 100):
            pred = grid.average_velocity(x, rates, torch.tensor([step]), 100)
            torch.testing.assert_close(pred.flatten(), current * 100 / step, rtol=1e-9, atol=1e-10)
    expected = torch.autograd.grad(current.square().sum(), logits, retain_graph=True)[0]
    actual = torch.autograd.grad(pred.square().sum(), logits)[0]
    torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-10)


def test_joint_exchange_readout_and_disabled_path(tmp_path):
    torch.set_num_threads(1)
    train.seed_everything(88, strict=True)
    root = tmp_path/'data'
    front = root/'raw/FRONT'
    front.mkdir(parents=True)
    y, x = np.mgrid[-70:71, -70:71]
    valid = (x*x + y*y < 52**2) & ((x != 8) | (y > 23))
    pre = 44 + .01*x + .03*np.cos(y) + .1 * np.sin(.5 * x) * np.cos(.1 * y)
    for name, jump in [('pre', 0.), ('post', .4)]:
        np.save(front/f'1_{name}.npy', (pre + jump)*valid)
    values = [60., .7, 45., 530.]
    stats = dict(clinical=dict(mean=[50., 1., 44., 540.],std=[10., .4, 1., 25.]),
                 image=dict(minimum=40.,maximum=50.,scale=10.,mean_change=np.full((128,128),.01).tolist()),
                 sia=dict(mean=[.2,.3],std=[.5,.6],polar_median_magnitude=.5,polar_initial_phase=.4))
    flags = ['--model','fm_sia','--data_root',str(root),'--excel_path',str(root/'book'),'--conditions',*CASE_FIELDS,
             '--sia_prediction','polar_direct','--image_backbone','power_change_fno','--mean_change_reference',
             '--image_loss_units','diopter','--fusion_method','film','--lambda_sia','2','--device','cpu',
             '--fno_modes','6','6','--fno_hidden_channels','8','--fno_layers','2','--strict_determinism',
             '--invalid_zero','--save_predictions','--curvature_flow']
    args = train.get_args(flags + ['exchange'])
    df = pd.DataFrame([dict(label_index=1, delta_front_X=.4, delta_front_Y=.2, **dict(zip(CASE_FIELDS,values)))])
    sample = train.make_dataset(args, df, [1], stats, training=True)[0]
    batch = torch.utils.data.default_collate([sample])
    model, cpu = train.build_model(args, stats), torch.device('cpu')
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scores = train.train_one_epoch(model, [batch], optimizer, cpu, balancer=train.build_task_balancer(args,model,cpu))
    assert np.isfinite(scores['loss'])
    for part in (model.condition_encoder, model.unet.fno, model.sia_readout):
        assert any(optimizer.state[p].get('exp_avg', torch.zeros(1)).abs().sum() > 0 for p in part.parameters())
    model.eval()
    point = train.sample_batch(model, batch, args, cpu)
    perturbed = dict(batch, input=torch.where(batch['mask_pre'].bool(), batch['input'], torch.nan),
                     target=torch.full_like(batch['target'], torch.nan), mask_post=torch.zeros_like(batch['mask_post']))
    again = train.sample_batch(model, perturbed, args, cpu)
    for key in ('pred','pred_no_exchange','sia_vector','sia'):
        torch.testing.assert_close(point[key], again[key])
    pooled = train.get_args(flags + ['pooled'])
    parent = train.build_model(pooled, stats)
    parent.load_state_dict(model.state_dict(), strict=True)
    control = train.sample_batch(parent.eval(), batch, pooled, cpu)
    torch.testing.assert_close(point['pred_no_exchange'], control['pred'])
    torch.testing.assert_close(point['sia_vector'], control['sia_vector'])
    assert (point['pred'] - control['pred']).abs().max() > 1e-7
    destination = tmp_path/'val'
    train.evaluate(model, [batch], cpu, args, stats, destination, partition='val')
    path = destination/'000000_no_exchange_raw.npy'
    row = pd.read_csv(destination/'predictions.csv').iloc[0]
    assert row['no_exchange_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    known = batch['mask_pre'][0, 0].numpy().astype(bool)
    expected = np.where(known, control['pred'][0, 0].numpy()*10+40, np.nan)
    np.testing.assert_allclose(np.load(path), expected, atol=2e-5)
    checkpoint = tmp_path/'selected.pth'
    try:
        torch.save(dict(pipeline_version=train.PIPELINE_VERSION,config=train.run_config(args),
                        model=model.state_dict(),stats=stats,ema=None),checkpoint)
        restored, config, saved, _ = load_checkpoint(checkpoint, 'cpu', cpu_threads=1)
    finally:
        checkpoint.unlink(missing_ok=True)
    _, arrays = predict_case(restored, config, saved, cpu, front/'1_pre.npy', values)
    np.testing.assert_allclose(arrays['post_prediction_raw'], np.load(destination/'000000_pred_raw.npy'), atol=2e-5)
    np.testing.assert_allclose(arrays['sia_vector_samples'][0], point['sia_vector'][0].numpy(), atol=2e-5)
