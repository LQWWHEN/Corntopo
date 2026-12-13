"""Pre-only geometry, independent linear algebra, and one synthetic integrated step."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cddpm'))
import train
from case_context import CASE_FIELDS
from model.projected_power import preoperative_frame, project
from predict import load_checkpoint, predict_case


def test_irregular_mask_matches_direct_least_squares():
    torch.set_num_threads(1)
    rng = np.random.default_rng(91)
    valid = rng.random((23, 29)) > 0.22
    p, m, field = rng.normal(size=(3, *valid.shape))
    columns = [np.ones(int(valid.sum()))]
    for a in (p, m):
        columns.append(a[valid])
        for sigma in (1., 2., 4.):
            num = gaussian_filter(np.where(valid, a, 0.), sigma, mode='constant')
            den = gaussian_filter(valid.astype(float), sigma, mode='constant')
            columns.append((a[valid] - num[valid] / den[valid]))
    u = np.column_stack(columns)
    expected = u @ np.linalg.lstsq(u, field[valid], rcond=None)[0]

    def batch(x):
        return torch.as_tensor(x)[None, None]

    frame = preoperative_frame(batch(np.where(valid, p, np.nan)), batch(m), batch(valid))
    direction = batch(field).requires_grad_()
    out = project(direction, frame)
    np.testing.assert_allclose(out.detach().numpy()[0, 0][valid], expected, atol=1e-10)
    assert torch.count_nonzero(out[0, 0][~batch(valid)[0, 0]]) == 0
    torch.testing.assert_close(project(out, frame), out, atol=1e-10, rtol=1e-9)
    other = batch(rng.normal(size=valid.shape))
    (out * other).sum().backward()
    torch.testing.assert_close(direction.grad, project(other, frame), atol=1e-10, rtol=1e-9)


def test_rank_loss_and_per_eye_independence():
    torch.set_num_threads(1)
    torch.manual_seed(91)
    m = torch.zeros(2, 1, 28, 28)
    p = torch.randn_like(m)
    p[0] = .5
    known = torch.ones_like(p)
    known[:, :, :5, 2:6] = 0
    values = torch.randn_like(p)
    frame = preoperative_frame(p, m, known)
    out = project(values, frame)
    expected = known[0] * (values[0] * known[0]).sum() / known[0].sum()
    torch.testing.assert_close(out[0], expected)
    single = preoperative_frame(p[1:], m[1:], known[1:])
    torch.testing.assert_close(out[1:], project(values[1:], single))
    smooth, span = values * known, p * known
    mixed = smooth + project(span - smooth, frame)
    torch.testing.assert_close(project(mixed, frame), span)
    torch.testing.assert_close(mixed - project(mixed, frame), smooth - out)


def test_projected_joint_step_and_pre_only_reload(tmp_path):
    torch.set_num_threads(1)
    train.seed_everything(91, strict=True)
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
             '--image_loss_units','diopter','--fusion_method','film','--lambda_sia','1','--device','cpu',
             '--fno_modes','6','6','--fno_hidden_channels','8','--fno_layers','2','--strict_determinism',
             '--invalid_zero','--save_predictions','--curvature_flow']
    args = train.get_args(flags + ['projected'])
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
    for key in ('pred','sia_vector','sia'):
        torch.testing.assert_close(point[key], again[key])
    parent_args = train.get_args(flags + ['source'])
    parent = train.build_model(parent_args, stats)
    parent.load_state_dict(model.state_dict(), strict=True)
    control = train.sample_batch(parent.eval(), batch, parent_args, cpu)
    torch.testing.assert_close(point['sia_vector'], control['sia_vector'])
    frame = preoperative_frame(batch['input'], model.reference(batch['input'], batch['mask_pre']),
                               batch['mask_pre'])
    difference = point['pred'] - control['pred']
    assert difference.abs().max() > 1e-7
    torch.testing.assert_close(project(difference, frame), difference, atol=2e-6, rtol=1e-5)
    destination = tmp_path/'val'
    train.evaluate(model, [batch], cpu, args, stats, destination, partition='val')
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
