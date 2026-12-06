"""Check shared point prediction, training support, and saved-run integration."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cddpm'))
from case_context import CASE_FIELDS
import dataloader
from model.masked_haar import coarse_moments, make_haar_support
from predict import load_checkpoint, predict_case
import train


@pytest.fixture
def fold_inputs(tmp_path):
    argv = ['--excel_path', 'unused', '--data_root', str(tmp_path), '--save_dir', str(tmp_path / 'run'),
            '--mean_change_reference', '--image_backbone', 'power_change_fno', '--fusion_method', 'film', '--image_loss_units', 'diopter',
            '--conditions', *CASE_FIELDS, '--lambda_sia', '1', '--save_checkpoints', '--save_predictions',
            '--validation_only', '--num_workers', '0', '--sample_steps', '1', '--fno_modes', '8', '8',
            '--fno_hidden_channels', '32', '--fno_layers', '3', '--fno_domain_padding', '0']
    rows = []
    raw = tmp_path / 'raw' / 'FRONT'
    raw.mkdir(parents=True)
    for label, change in enumerate((2., 8., 20., 40.)):
        clinical = dict(zip(CASE_FIELDS, (42. + label, 1. + .1 * label, 43. + label, 530. + label)))
        rows.append(dict(label_index=label, delta_front_X=.2 + .1 * label, delta_front_Y=.3, **clinical))
        pre = np.full((128, 128), 40. + label, dtype=np.float32)
        pre[0, 0] = np.nan
        post = pre + change
        post[0, 1] = np.nan
        np.save(raw / f'{label}_pre.npy', pre)
        np.save(raw / f'{label}_post.npy', post)
    return argv, pd.DataFrame(rows), dict(fold=1, train=[0, 1], val=[2], test=[3])


def test_cli_fold_reference_and_resume(fold_inputs, monkeypatch):
    argv, table, fold = fold_inputs
    argv += ['--masked_haar_endpoint', 'haar']
    args = train.get_args(argv)
    assert args.epochs == 200 and args.best_metric == 'MAE' and args.eval_samples == 1
    assert train.saved_config_value({}, 'masked_haar_endpoint') == 'none'
    assert train.get_args(argv + ['--lambda_sia', '.5']).lambda_sia == .5
    for extra in (['--shortcut_field_flow'], ['--sample_steps', '2'], ['--best_metric', 'SIA_MAE'],
                  ['--eval_samples', '2'], ['--fno_hidden_channels', '64']):
        with pytest.raises(ValueError, match='Masked Haar endpoint|Shortcut field flow'):
            train.get_args(argv + extra)

    class ReachedModelConstruction(Exception):
        pass

    fitted, datasets = [], []
    original_dataset = train.make_dataset

    def check_datasets(*args, **kwargs):
        dataset = original_dataset(*args, **kwargs)
        datasets.append((dataset.labels, kwargs['training'], 'center_role' in dataset[0]))
        return dataset

    def capture_stats(_args, stats):
        fitted.append(stats)
        raise ReachedModelConstruction

    monkeypatch.setattr(train, 'make_dataset', check_datasets)
    monkeypatch.setattr(train, 'build_model', capture_stats)
    device = torch.device('cpu')
    with pytest.raises(ReachedModelConstruction):
        train.run_fold(args, table, fold, device)
    assert datasets == [([0, 1], True, False), ([2], False, False)]
    stats = fitted[0]
    assert stats['image']['scale'] == 9.
    mean_change = np.asarray(stats['image']['mean_change'])
    np.testing.assert_allclose(mean_change[1:, :], 5. / 9.)
    np.testing.assert_array_equal(mean_change[0, :2], 0.)
    assert 'symmetric_residual_roles' not in stats
    folder = Path(args.save_dir) / 'fold_01'
    checkpoint = folder / 'last.pth'
    torch.save(dict(pipeline_version=train.PIPELINE_VERSION, fold=fold, config=vars(args), stats=stats), checkpoint)

    def fail_if_refitted(*_args, **_kwargs):
        pytest.fail('Resume refitted the training reference')

    monkeypatch.setattr(dataloader, 'fit_mean_power_change', fail_if_refitted)
    try:
        with pytest.raises(ReachedModelConstruction):
            train.run_fold(train.get_args(argv + ['--resume']), table, fold, device)
        assert fitted[1] == stats
        receipt = json.loads((folder / 'normalization.json').read_text(encoding='utf-8'))
        assert receipt == train.normalization_record(stats)
        with pytest.raises(ValueError, match='Resume configuration changed'):
            train.run_fold(train.get_args(argv + ['--resume', '--masked_haar_endpoint', 'dense']), table, fold, device)
    finally:
        checkpoint.unlink()


@pytest.mark.parametrize('kind', ['haar', 'dense'])
def test_both_paths_share_physical_objective_and_point_output(fold_inputs, kind):
    torch.set_num_threads(1)
    torch.manual_seed(73)
    argv, _, _ = fold_inputs
    args = train.get_args(argv + ['--masked_haar_endpoint', kind, '--lambda_sia', '.5'])
    stats = dict(image=dict(scale=4., mean_change=torch.full((128, 128), .25)),
                 sia=dict(mean=[1., 2.], std=[.3, .4]))
    model = train.build_model(args, stats)
    assert train.build_task_balancer(args, model, torch.device('cpu')) is None
    pre = torch.full((2, 1, 128, 128), .1)
    clinical, known = torch.zeros(2, 4), torch.ones_like(pre, dtype=torch.bool)
    known[1, :, 0, 0] = False
    pre[~known] = torch.nan
    reference = torch.where(known, pre + .25, 0.)
    point = model.sample(pre, clinical=clinical, pre_mask=known)
    torch.testing.assert_close(point['pred'], reference)
    torch.testing.assert_close(point['sia_vector'], torch.zeros(2, 2))
    unmeasured_pre = torch.where(known, pre, 1e6)
    common = known.clone()
    common[1] = False
    fine = (2. * (torch.arange(128) % 2) - 1.) / 4.
    post = torch.where(common, reference + fine, torch.nan)
    q = torch.tensor([[1., 0.], [0., 2.]])
    loss = model(pre, post, q, clinical=clinical, mask=common, pre_mask=known)
    with torch.no_grad():
        changed = model(unmeasured_pre, torch.where(common, post, -1e6), q,
                        clinical=clinical, mask=common, pre_mask=known)
    torch.testing.assert_close(changed['loss'], loss['loss'])
    for key, expected in (('loss_image_pixel', 1.), ('loss_image_fine_unweighted', 1.),
                          ('loss_image', 1.25), ('loss_sia', 1.25), ('loss', 1.875)):
        torch.testing.assert_close(loss[key], torch.tensor(expected))
    loss['loss'].backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    assert torch.count_nonzero(model.coarse.sia[-1].bias.grad)
    with torch.no_grad():
        for parameter in model.detail.parameters():
            parameter.add_(.05 * torch.randn_like(parameter))
    full = model.sample(pre, clinical=clinical, pre_mask=known)
    coarse = model.sample(pre, clinical=clinical, pre_mask=known, coarse_only=True)
    assert torch.count_nonzero(full['pred'] - coarse['pred'])
    support = make_haar_support(known)
    torch.testing.assert_close(coarse_moments(full['pred'], support), coarse_moments(coarse['pred'], support),
                               rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(model.sample(unmeasured_pre, clinical=clinical, pre_mask=known)['pred'], full['pred'])
    assert torch.count_nonzero(full['pred'][~known]) == 0
    torch.testing.assert_close(full['sia_vector'], coarse['sia_vector'])


@pytest.mark.parametrize('kind', ['haar', 'dense'])
def test_checkpoint_point_predictions_match_validation_and_single_case(fold_inputs, tmp_path, kind):
    torch.set_num_threads(1)
    argv, table, fold = fold_inputs
    args = train.get_args(argv + ['--masked_haar_endpoint', kind])
    labels = fold['train']
    image = train.fit_image_stats(args, labels)
    image['mean_change'] = dataloader.fit_mean_power_change(args, labels, image['scale'])
    stats = dict(image=image, clinical=train.feature_stats(table, labels, args.conditions),
                 sia=train.fit_sia_stats(args, table, labels))
    model = train.build_model(args, stats).eval()
    with torch.no_grad():
        model.coarse.sia[-1].bias.copy_(torch.tensor([0., -2.]))
    checkpoint = tmp_path / 'best_image.pth'
    torch.save(dict(pipeline_version=train.PIPELINE_VERSION, config=vars(args), stats=stats,
                    model=model.state_dict(), ema=None), checkpoint)
    try:
        restored, config, saved_stats, device = load_checkpoint(checkpoint, 'cpu', cpu_threads=1)
        assert config.masked_haar_endpoint == restored.detail_kind == kind
        training = train.make_dataset(config, table, labels, saved_stats, training=True)
        training_batch = next(iter(train.make_loader(training, config, device)))
        assert 'center_role' not in training_batch
        assert torch.isfinite(train.forward_batch(restored, training_batch, device)['loss'])
        dataset = train.make_dataset(config, table, fold['val'], saved_stats)
        loader = train.make_loader(dataset, config, device)
        batch = next(iter(loader))
        inputs = {key: batch[key] for key in ('input', 'condition', 'mask_pre', 'label')}
        expected = train.sample_batch(model, inputs, args, device)
        actual = train.sample_batch(restored, inputs, config, device)
        for key in ('pred', 'sia_vector', 'sia'):
            torch.testing.assert_close(actual[key], expected[key])
        out = tmp_path / 'validation'
        train.evaluate(restored, loader, device, config, saved_stats, out, partition='val')
        receipt = json.loads((out / 'evaluation.json').read_text(encoding='utf-8'))
        assert (receipt['masked_haar_endpoint'], receipt['point_ode_steps'], receipt['eval_samples']) == (kind, 0, 1)
        clinical = table.loc[table.label_index == 2, config.conditions].iloc[0].tolist()
        pre_path = tmp_path / 'raw' / 'FRONT' / '2_pre.npy'
        record, arrays = predict_case(restored, config, saved_stats, device, pre_path, clinical, seed=17)
        assert (record['masked_haar_endpoint'], record['pred_SIA_D'], record['pred_axis_deg']) == (kind, 2., 135.)
        np.testing.assert_allclose(arrays['post_prediction_raw'], np.load(out / '000000_pred_raw.npy'), equal_nan=True)
        with pytest.raises(ValueError, match='one deterministic endpoint'):
            predict_case(restored, config, saved_stats, device, pre_path, clinical, samples=2)
    finally:
        checkpoint.unlink()
