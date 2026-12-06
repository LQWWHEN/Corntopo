"""Check fold-wide shortcut fitting, normal resume and checkpoint point inference."""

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
from predict import load_checkpoint, predict_case
import train


@pytest.fixture
def inputs(tmp_path):
    args = ['--excel_path', 'unused', '--data_root', str(tmp_path), '--save_dir', str(tmp_path / 'run'),
            '--shortcut_field_flow', '--mean_change_reference', '--image_backbone', 'power_change_fno',
            '--fusion_method', 'film', '--conditions', *CASE_FIELDS, '--lambda_sia', '1.2',
            '--save_checkpoints', '--validation_only', '--num_workers', '0', '--sample_steps', '9',
            '--fno_modes', '4', '4', '--fno_hidden_channels', '8', '--fno_layers', '2']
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
    return args, pd.DataFrame(rows), dict(fold=1, train=[0, 1], val=[2], test=[3])


def test_full_fold_template_and_resume_without_patient_roles(inputs, monkeypatch):
    argv, table, fold = inputs
    args = train.get_args(argv)
    assert args.shortcut_field_flow and args.epochs == 200
    assert train.build_task_balancer(args, None, torch.device('cpu')) is None
    assert train.saved_config_value({}, 'shortcut_field_flow') is False
    for extra in (['--case_context_flow'], ['--symmetric_residual_flow'], ['--loss_balance', 'dwa'],
                  ['--eval_samples', '2']):
        with pytest.raises(ValueError, match='Shortcut field flow|shortcut field flow'):
            train.get_args(argv + extra)

    class ReachedModelConstruction(Exception):
        pass

    reached = []
    datasets = []
    original_dataset = train.make_dataset

    def record_dataset(*args, **kwargs):
        dataset = original_dataset(*args, **kwargs)
        datasets.append((dataset.labels, kwargs['training'], 'center_role' in dataset[0]))
        return dataset

    def capture_stats(_args, stats):
        reached.append(stats)
        raise ReachedModelConstruction

    monkeypatch.setattr(train, 'make_dataset', record_dataset)
    monkeypatch.setattr(train, 'build_model', capture_stats)
    device = torch.device('cpu')
    with pytest.raises(ReachedModelConstruction):
        train.run_fold(args, table, fold, device)
    assert datasets == [([0, 1], True, False), ([2], False, False)]
    stats = reached[0]
    assert stats['image']['scale'] == 9.
    np.testing.assert_allclose(np.asarray(stats['image']['mean_change'])[1:, :], 5. / 9.)
    assert 'symmetric_residual_roles' not in stats
    folder = Path(args.save_dir) / 'fold_01'
    last = folder / 'last.pth'
    torch.save(dict(pipeline_version=train.PIPELINE_VERSION, fold=fold, config=vars(args), stats=stats), last)

    def fail_if_refitted(*_args, **_kwargs):
        pytest.fail('Shortcut resume refitted the frozen training mean change')

    monkeypatch.setattr(dataloader, 'fit_mean_power_change', fail_if_refitted)
    try:
        with pytest.raises(ReachedModelConstruction):
            train.run_fold(train.get_args(argv + ['--resume']), table, fold, device)
        assert reached[1] == stats
        assert datasets[-2:] == [([0, 1], True, False), ([2], False, False)]
    finally:
        last.unlink()


def test_checkpoint_returns_same_zero_step_point_in_batch_and_single_case(tmp_path, inputs):
    torch.set_num_threads(1)
    argv, table, fold = inputs
    args = train.get_args(argv)
    train_labels = fold['train']
    image = train.fit_image_stats(args, train_labels)
    image['mean_change'] = dataloader.fit_mean_power_change(args, train_labels, image['scale'])
    stats = dict(image=image, clinical=train.feature_stats(table, train_labels, args.conditions),
                 sia=train.fit_sia_stats(args, table, train_labels))
    model = train.build_model(args, stats).eval()
    checkpoint = tmp_path / 'best_image.pth'
    torch.save(dict(pipeline_version=train.PIPELINE_VERSION, config=vars(args), stats=stats,
                    model=model.state_dict(), ema=None), checkpoint)
    try:
        restored, config, saved_stats, device = load_checkpoint(checkpoint, 'cpu', cpu_threads=1)
        assert config.shortcut_field_flow and not config.symmetric_residual_flow
        training = train.make_dataset(config, table, train_labels, saved_stats, training=True)
        training_batch = next(iter(train.make_loader(training, config, device)))
        assert 'center_role' not in training_batch
        with torch.no_grad():
            losses = train.forward_batch(restored, training_batch, device)
        assert all(torch.isfinite(losses[key]) for key in ('loss', 'loss_image', 'loss_sia'))
        dataset = train.make_dataset(config, table, fold['val'], saved_stats)
        loader = train.make_loader(dataset, config, device)
        batch = next(iter(loader))
        pre_only = {key: batch[key] for key in ('input', 'condition', 'mask_pre', 'label')}
        assert torch.count_nonzero(restored.evaluation_source(batch['label'], 3, 0)) == 0
        expected = train.sample_batch(model, pre_only, args, device)
        actual = train.sample_batch(restored, pre_only, config, device)
        for key in ('pred', 'sia_vector', 'sia'):
            torch.testing.assert_close(actual[key], expected[key])
        out = tmp_path / 'validation'
        config.save_predictions = True
        train.evaluate(restored, loader, device, config, saved_stats, out, partition='val')
        receipt = json.loads((out / 'evaluation.json').read_text(encoding='utf-8'))
        assert receipt['shortcut_field_flow'] and 'symmetric_residual_flow' not in receipt
        assert (receipt['point_ode_steps'], receipt['steps']) == (0, config.sample_steps)
        clinical = table.loc[table.label_index == 2, config.conditions].iloc[0].tolist()
        pre_path = tmp_path / 'raw' / 'FRONT' / '2_pre.npy'
        single, arrays = predict_case(restored, config, saved_stats, device, pre_path, clinical, seed=17)
        assert single['shortcut_field_flow'] and single['point_ode_steps'] == 0
        np.testing.assert_allclose(arrays['post_prediction_raw'], np.load(out / '000000_pred_raw.npy'), equal_nan=True)
        np.testing.assert_allclose([single['pred_delta_X'], single['pred_delta_Y']], actual['sia_vector'][0])
        with pytest.raises(ValueError, match='one deterministic center'):
            predict_case(restored, config, saved_stats, device, pre_path, clinical, samples=2)
    finally:
        checkpoint.unlink()
