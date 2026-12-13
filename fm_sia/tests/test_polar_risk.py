"""Independent quadrature and decision checks plus one remote synthetic integration step."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cddpm'))
import train
from case_context import CASE_FIELDS
from model.polar_risk import ANGULAR, RADIAL, STEP, PolarRisk, fit_bins
from predict import load_checkpoint, predict_case


def fixture():
    vectors = np.array([[.1, .2], [.6, .5], [.4, -.1]])
    bins = fit_bins(np.linalg.norm(vectors, axis=1), vectors, 2.96)
    return bins, PolarRisk(bins, 2.96)


def test_linear_and_circular_scores_by_independent_quadrature():
    torch.set_num_threads(1)
    bins, risk = fixture()
    rng = np.random.default_rng(92)
    p = rng.dirichlet(np.ones(RADIAL))
    a = rng.dirichlet(np.ones(ANGULAR))
    target = torch.tensor([[-.55, -.02]], dtype=torch.float64)
    linear, circular = risk.scores(torch.tensor(p[None]), torch.tensor(a[None]), target, .1)

    def quadrature(edges, probability, y, distance):
        n = 48
        points = (edges[:-1, None] + np.diff(edges)[:, None] * (np.arange(n) + .5) / n).ravel()
        w = np.repeat(probability, n) / n
        return w @ distance(points - y) - .5 * w @ distance(points[:, None] - points) @ w

    observed = target[0].numpy()
    expected = quadrature(np.array(bins['edges']), p, np.linalg.norm(observed), np.abs)
    np.testing.assert_allclose(linear.item(), expected, atol=1e-5)
    edges = 2.96 + STEP * (np.arange(ANGULAR + 1) - .5)
    expected = quadrature(edges, a, np.arctan2(*observed[::-1]),
                          lambda x: np.abs(np.angle(np.exp(1j*x))) * (2 / np.pi))
    np.testing.assert_allclose(circular.item(), expected, atol=1e-5)


def test_medians_cover_seam_antipode_and_unstable_targets():
    bins, risk = fixture()
    rng = np.random.default_rng(12)
    a = rng.dirichlet(np.ones(ANGULAR), 4)
    a[0] = 0
    a[0, [0, -1]] = [.6, .4]
    a[1] = 0
    a[1, [0, ANGULAR // 2]] = [.35, .65]
    p = rng.dirichlet(np.ones(RADIAL), 4)
    radial, angular = torch.tensor(p), torch.tensor(a, requires_grad=True)
    q, r = risk.decide(radial, angular)
    for i in range(len(p)):
        expected = np.interp(.5, np.r_[0., np.cumsum(p[i])], bins['edges'])
        np.testing.assert_allclose(r[i], expected, atol=1e-10)
    np.testing.assert_allclose(q.norm(dim=-1), r, atol=1e-10)
    # Both analytic decisions and a dense search are evaluated by sub-bin integration.
    sub = 96
    points = 2.96 + STEP * ((np.arange(sub * ANGULAR) + .5) / sub - .5)
    masses = np.repeat(a, sub, axis=1) / sub
    chosen = np.arctan2(q[:, 1].numpy(), q[:, 0].numpy())
    def errors(angles):
        d = points - angles[:, None]
        return np.abs(np.arctan2(np.sin(d), np.cos(d)))
    value = (errors(chosen) * masses).sum(1)
    grid = np.linspace(-np.pi, np.pi, 3601)
    brute = np.minimum.reduce([(masses @ errors(s).T).min(1) for s in np.array_split(grid, 30)])
    assert np.all(value < brute + 2e-5)
    # A shared rotation of the angular reference and truth preserves the score.
    theta = .67
    rotation = torch.tensor([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    rotated = PolarRisk(bins, 2.96 + theta)
    torch.testing.assert_close(rotated.decide(radial, angular)[0], q @ rotation)
    torch.testing.assert_close(rotated.scores(radial, angular, q @ rotation, .1),
                               risk.scores(radial, angular, q, .1))
    _, axis = risk.scores(radial, angular, q * 0., .1)
    axis.backward()
    assert axis == 0 and torch.count_nonzero(angular.grad) == 0


def test_risk_head_step_and_pre_only_reload(tmp_path):
    torch.set_num_threads(1)
    train.seed_everything(92, strict=True)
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
    args = train.get_args(flags + ['source', '--polar_risk_readout'])
    df = pd.DataFrame([dict(label_index=1, delta_front_X=.4, delta_front_Y=.2, **dict(zip(CASE_FIELDS,values)))])
    extra = pd.DataFrame([dict(label_index=2, delta_front_X=-.3, delta_front_Y=.1),
                          dict(label_index=3, delta_front_X=.01, delta_front_Y=.02),
                          dict(label_index=4, delta_front_X=.5, delta_front_Y=.1)])
    pool = pd.concat([df, extra], ignore_index=True)
    stats['sia'] = train.fit_sia_stats(args, pool, [1, 2, 3])
    pool.loc[3, 'delta_front_X'] = 90.
    assert stats['sia'] == train.fit_sia_stats(args, pool, [1, 2, 3])
    assert sum(stats['sia']['risk_bins']['radial']) == 3
    assert sum(stats['sia']['risk_bins']['angular']) == 2
    sample = train.make_dataset(args, df, [1], stats, training=True)[0]
    batch = torch.utils.data.default_collate([sample])
    parent_args = train.get_args(flags + ['source'])
    assert 'polar_risk_readout' not in train.run_config(parent_args)
    train.seed_everything(92, strict=True)
    parent = train.build_model(parent_args, stats)
    train.seed_everything(92, strict=True)
    model, cpu = train.build_model(args, stats), torch.device('cpu')
    image = train.sample_batch(parent.eval(), batch, parent_args, cpu)['pred']
    torch.testing.assert_close(image, train.sample_batch(model.eval(), batch, args, cpu)['pred'], atol=0, rtol=0)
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
    for key in ('pred','sia_vector','sia','risk_masses','risk_mean_vector'):
        torch.testing.assert_close(point[key], again[key])
    destination = tmp_path/'val'
    train.evaluate(model, [batch], cpu, args, stats, destination, partition='val')
    row = pd.read_csv(destination/'predictions.csv').iloc[0]
    np.testing.assert_allclose(json.loads(row['risk_masses']), point['risk_masses'][0].numpy())
    np.testing.assert_allclose([row['risk_mean_X_D'], row['risk_mean_Y_D']], point['risk_mean_vector'][0].numpy())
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
