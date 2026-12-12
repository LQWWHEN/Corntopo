"""Targeted arithmetic, gradient and maintenance-entrypoint checks for 080."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.special import ellipe

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cddpm'))
from model.clinical_mixture_endpoint import (
    IMAGE_POINT_RULE, SIA_POINT_RULE, Mixture, fit_sia_rbf_mean, gaussian_expected_radius,
    mixture_log_prob, mixture_rbf_expectation, radius_quadrature, rbf_features,
)
from predict import load_checkpoint, predict_case
import train


@pytest.fixture
def endpoint_args(tmp_path):
    recipe = Path(__file__).resolve().parents[1] / 'research/configs/iteration080.json'
    overrides = json.loads(recipe.read_text(encoding='utf-8'))
    argv = ['--model', 'fm_sia', '--excel_path', 'unused', '--data_root', str(tmp_path), '--device', 'cpu',
            '--save_dir', str(tmp_path/'run'), '--k_folds', '3', '--epochs', '200', '--batch_size', '8',
            '--num_workers', '0', '--visualize_n', '0']
    for key, value in overrides.items():
        if isinstance(value, bool):
            if value:
                argv.append(f'--{key}')
        else:
            values = value if isinstance(value, list) else [value]
            argv.extend([f'--{key}', *map(str, values)])
    official = train.get_args(argv)
    assert (official.clinical_mixture_endpoint, official.sample_steps, official.eval_samples,
            official.best_metric, official.epochs, official.k_folds) == (True, 1, 1, 'MAE', 200, 3)
    with pytest.raises(ValueError, match='Clinical mixture endpoint'):
        train.get_args(argv + ['--eval_samples', '2'])
    with pytest.raises(ValueError, match='Clinical mixture endpoint'):
        train.get_args(argv + ['--shortcut_field_flow'])
    assert train.saved_config_value({}, 'clinical_mixture_endpoint') is False
    args = train.get_args(argv + ['--fno_modes', '4', '4', '--fno_hidden_channels', '8', '--fno_layers', '1',
                                  '--clinical_embed_dim', '16'])
    stats = dict(image=dict(minimum=40., maximum=50., scale=10., mode='train_minmax', clip=False,
                            mean_change=torch.full((128, 128), .02).tolist()),
                 clinical=None, sia=dict(mean=[0., 0.], std=[1., 1.]),
                 sia_rbf_mean=rbf_features(torch.tensor([[.2, .4], [-.35,.1]], dtype=torch.float64)).mean(0).tolist())
    cfg = train.run_config(args)
    assert cfg['clinical_mixture_endpoint']
    args.clinical_mixture_endpoint = False
    assert 'clinical_mixture_endpoint' not in train.run_config(args)
    args.clinical_mixture_endpoint = True
    return args, stats


def test_full_covariance_density_rbf_and_train_fold_isolation():
    logits = torch.tensor([[.2, -.7, .1]], dtype=torch.float64)
    means = torch.tensor([[[.4, -.2], [-.8, .3], [.2, .44]]], dtype=torch.float64)
    chol = torch.tensor([[[[.24, 0.], [.11, .42]],
                          [[.73, 0.], [-.29, .32]],
                          [[.32, 0.], [.18, .53]]]], dtype=torch.float64)
    target = torch.tensor([[.1, .55]], dtype=torch.float64)
    normal = torch.distributions.MultivariateNormal(means, scale_tril=chol)
    expected_log = (normal.log_prob(target[:, None]) + logits.log_softmax(-1)).logsumexp(-1)
    torch.testing.assert_close(mixture_log_prob(target, logits, means, chol), expected_log)
    nodes, weights = np.polynomial.hermite.hermgauss(35)
    grid = torch.tensor(np.stack(np.meshgrid(nodes, nodes, indexing='ij'), axis=-1).reshape(-1, 2))
    grid_weights = torch.tensor(np.outer(weights, weights).ravel() / np.pi)
    physical = means.unsqueeze(-2) + (2 ** .5 * grid) @ chol.transpose(-2, -1)
    reference = (rbf_features(physical) * grid_weights[:, None]).sum(-2)
    reference = (reference * logits.softmax(-1).unsqueeze(-1)).sum(1)
    torch.testing.assert_close(mixture_rbf_expectation(logits, means, chol), reference, rtol=1e-7, atol=1e-9)

    nodes, weights = radius_quadrature()
    centered = torch.zeros(2, 2, dtype=torch.float64)
    factors = torch.diag_embed(torch.tensor([[.8, .03], [.6, .6]], dtype=torch.float64))
    expected_radii = centered.new_tensor([
        (.8 * (2 / np.pi) * ellipe(1 - (.03 / .8)**2)) * np.sqrt(np.pi / 2),
        .6 * np.sqrt(np.pi / 2),
    ])
    radii = gaussian_expected_radius(centered, factors, nodes, weights)
    torch.testing.assert_close(radii, expected_radii, atol=2e-12, rtol=0)
    rotation = centered.new_tensor([[.6, -.8], [.8, .6]])
    shifted = means[0, :2]
    rotated_covariance = rotation @ factors @ factors.transpose(-2, -1) @ rotation.T
    rotated = gaussian_expected_radius(shifted @ rotation.T, torch.linalg.cholesky(rotated_covariance), nodes, weights)
    original = gaussian_expected_radius(shifted, factors, nodes, weights)
    torch.testing.assert_close(rotated, original, atol=2e-12, rtol=0)

    frame = pd.DataFrame(dict(label_index=[4, 5, 6], x=[.4, -1., float('nan')], y=[.5, .1, 100.]))
    fitted = fit_sia_rbf_mean(frame, [4, 5], ['x', 'y'])
    expected = rbf_features(torch.tensor([[.4, .5], [-1., .1]], dtype=torch.float64)).mean(0).tolist()
    assert fitted == expected
    with pytest.raises(ValueError, match='outer training eye'):
        fit_sia_rbf_mean(frame, [6], ['x', 'y'])


def batch_inputs(batch_size=2):
    grid = torch.linspace(-1., 1., 128)
    y, x = torch.meshgrid(grid, grid, indexing='ij')
    pre = (.4 + .15 * x + .05 * y)[None, None].repeat(batch_size, 1, 1, 1)
    mask = (x.square() + y.square() <= .8)[None, None].expand_as(pre).clone()
    post_mask = mask.clone()
    post_mask[0, :, :48] = False
    post = torch.where(post_mask, pre + .055, float('nan'))
    clinical = torch.tensor([[.2, .3, -.4, .5]]).repeat(batch_size, 1)
    vector = torch.tensor([[.6, -.3]]).repeat(batch_size, 1)
    return dict(input=pre, mask_pre=mask, mask_post=post_mask, target=post, condition=clinical,
                sia_vector=vector, label=torch.arange(batch_size))


def test_fixed_mixture_training_step(endpoint_args):
    args, stats = endpoint_args
    device = torch.device('cpu')
    model = train.build_model(args, stats)
    balancer = train.build_task_balancer(args, model, device)
    assert balancer is None
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    values = train.train_one_epoch(model, [batch_inputs()], optimizer, device, None,
                                   reconstruction_domain='valid', balancer=balancer)
    assert values['loss'] == pytest.approx(values['loss_image'] + args.lambda_sia * values['loss_sia'])
    assert optimizer.state[model.mixture_head[-1].bias]['step'].item() == 1


def test_training_route_marginal_oracle_and_direction_fallback(endpoint_args):
    args, stats = endpoint_args
    torch.manual_seed(80)
    model = train.build_model(args, stats)
    batch = batch_inputs()
    batch['mask_post'][1] = False
    batch['target'][1] = float('nan')
    losses = train.forward_batch(model, batch, torch.device('cpu'), 'valid')
    torch.testing.assert_close(losses['loss_image'], .5 * (losses['loss_conditional_image'] +
                                                         losses['loss_marginal_image']))
    torch.testing.assert_close(losses['loss'], losses['loss_image'] + args.lambda_sia * losses['loss_sia'])
    mixture_grad = torch.autograd.grad(losses['loss_marginal_image'], model.mixture_head[-1].bias, retain_graph=True)[0]
    assert torch.isfinite(mixture_grad).all() and mixture_grad.abs().sum() > 0
    losses['loss'].backward()
    head_gradient = model.mixture_head[-1].bias.grad.reshape(3, 6)
    assert head_gradient[:, 4].abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.operator.parameters())

    model.eval()
    pre, clinical, known = batch['input'], batch['condition'], batch['mask_pre']
    diagnostic = model.predict_conditioned(pre, clinical, known, batch['sia_vector'])
    alternative = model.predict_conditioned(torch.where(known, pre, float('nan')), clinical, known, -batch['sia_vector'])
    ordinary = model.sample(pre, clinical=clinical, pre_mask=known)
    for key in ('marginal', 'training_moment', 'sia_vector', 'sia', 'mixture_logits'):
        torch.testing.assert_close(diagnostic[key], alternative[key])
    assert not torch.allclose(diagnostic['oracle'], alternative['oracle'])
    torch.testing.assert_close(ordinary['pred'], diagnostic['marginal'])
    assert (ordinary['pred'][~known] == 0).all()
    torch.testing.assert_close(ordinary['sia'], ordinary['sia_vector'].norm(dim=-1))

    means = torch.tensor([[[.5, 0.], [-.5, 0.], [0., 0.]]])
    chol = .3 * torch.eye(2)[None, None].expand(1, 3, -1, -1)
    mix = Mixture(torch.zeros(1, 3), means, chol)
    first = model.point_sia(mix)['sia_vector']
    assert first[0, 0] > 0 and first[0, 1] == 0
    undefined = model.point_sia(mix._replace(mean=torch.zeros_like(means)))
    assert undefined['sia'].item() == 0 and undefined['sia_vector'].count_nonzero() == 0


def test_point_readback_archive_and_single_eye_agree(endpoint_args, tmp_path):
    args, stats = endpoint_args
    torch.manual_seed(80)
    model = train.build_model(args, stats).eval()
    checkpoint = tmp_path/'selected.pth'
    torch.save(dict(pipeline_version=train.PIPELINE_VERSION, config=train.run_config(args), stats=stats,
                    model=model.state_dict(), ema=None), checkpoint)
    try:
        loaded, config, stored, cpu = load_checkpoint(checkpoint, 'cpu', cpu_threads=1)
    finally:
        checkpoint.unlink()
    assert train.normalization_record(stored)['sia_rbf_mean'] == stats['sia_rbf_mean']
    batch = batch_inputs(1)
    expected = train.sample_batch(model, batch, args, cpu)
    actual = train.sample_batch(loaded, batch, config, cpu)
    for key in ('pred', 'sia', 'sia_vector', 'sia_sample_std'):
        torch.testing.assert_close(actual[key], expected[key])
    assert actual['sia_samples'].shape == (1, 1) and actual['sia_sample_std'].count_nonzero() == 0
    out = tmp_path/'archived_test'
    # The maintained evaluation loader represents missing targets by normalized zero.
    batch['target'] = torch.nan_to_num(batch['target'])
    train.evaluate(loaded, [batch], cpu, config, stored, out, partition='test')
    metadata = json.loads((out/'evaluation.json').read_text())
    assert (metadata['clinical_mixture_endpoint'], metadata['point_sampling'],
            metadata['SIA_point_estimator'], metadata['point_ode_steps']) == (True, IMAGE_POINT_RULE, SIA_POINT_RULE, 0)

    raw = torch.where(batch['mask_pre'], batch['input'] * 10. + 40., float('nan'))
    source = tmp_path/'pre.npy'
    np.save(source, raw[0, 0].numpy())
    report, arrays = predict_case(loaded, config, stored, cpu, source, batch['condition'][0].tolist())
    expected_raw = torch.where(batch['mask_pre'], actual['pred'] * 10. + 40., float('nan'))[0, 0].numpy()
    np.testing.assert_allclose(arrays['post_prediction_raw'], expected_raw, atol=2e-5, equal_nan=True)
    np.testing.assert_allclose(arrays['sia_vector_samples'][0], actual['sia_vector'][0], atol=2e-5)
    assert report['clinical_mixture_endpoint'] and report['point_ode_steps'] == 0
    assert report['pred_SIA_D'] == pytest.approx(float(actual['sia'][0]), abs=2e-5)
