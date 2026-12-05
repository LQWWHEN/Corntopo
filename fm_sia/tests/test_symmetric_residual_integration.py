"""Verify the maintained center/distribution fold, training and point-prediction routes."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cddpm'))
from case_context import CASE_FIELDS
from model.fm_sia import JointFlowMatching
from patient_cv import symmetric_residual_roles
from predict import load_checkpoint, predict_case
from train import (PIPELINE_VERSION, build_model, build_task_balancer, evaluate,
                   fit_symmetric_residual_reference, get_args, make_dataset, make_loader,
                   normalization_record, sample_batch, saved_config_value, train_one_epoch)


def flow_cli(tmp_path):
    return ['--excel_path', 'unused', '--data_root', str(tmp_path), '--conditions', *CASE_FIELDS,
            '--fusion_method', 'film', '--lambda_sia', '1', '--symmetric_residual_flow',
            '--image_backbone', 'power_change_fno', '--mean_change_reference', '--num_workers', '0',
            '--fno_modes', '4', '4', '--fno_hidden_channels', '8', '--fno_layers', '2']


@pytest.fixture
def paired_data(tmp_path):
    rows = []
    for patient in range(9):
        for eye in range(1 + (patient < 7 and patient % 2 == 0)):
            fields = {name: 1. for name in CASE_FIELDS}
            fields.update(label_index=10 * patient + eye, delta_front_X=.3, delta_front_Y=.4)
            for side in ('pre', 'post'):
                fields.update({f'{side}_PATIENT_PatientID': f'synthetic-{patient}',
                               f'{side}_PATIENT_LastName': None, f'{side}_PATIENT_FirstName': None,
                               f'{side}_PATIENT_DateOfBirth': None})
            rows.append(fields)
    table = pd.DataFrame(rows)
    train = table.label_index[table.label_index < 70].tolist()
    roles, receipt = symmetric_residual_roles(table, train)
    maps = tmp_path / 'raw' / 'FRONT'
    maps.mkdir(parents=True)
    for label in table.label_index:
        pre = np.full((128, 128), 40., dtype=np.float32)
        pre[0, 0] = np.nan
        post = pre + (2. if roles.get(label, False) else 20.)
        post[0, 1] = np.nan
        np.save(maps / f'{label}_pre.npy', pre)
        np.save(maps / f'{label}_post.npy', post)
    stats = dict(image=dict(minimum=35., scale=25.), clinical=dict(mean=[0.] * 4, std=[2.] * 4),
                 sia=dict(mean=[.1, -.1], std=[.5, .6]))
    return table, train, roles, receipt, stats


def test_cli_flags_and_historical_default(tmp_path):
    args = get_args(flow_cli(tmp_path))
    assert vars(args)['symmetric_residual_flow'] is True
    assert args.epochs == 200 and args.eval_samples == 1
    assert build_task_balancer(args, None, 'cpu') is None
    for extra in (['--loss_balance', 'dwa'], ['--eval_samples', '2'], ['--zero_induced_source'],
                  ['--sia_prediction', 'polar_direct'], ['--use_ema'], ['--case_context_flow']):
        with pytest.raises(ValueError, match='Symmetric residual flow'):
            get_args(flow_cli(tmp_path) + extra)
    old_cli = [flag for flag in flow_cli(tmp_path) if flag != '--symmetric_residual_flow']
    assert get_args(old_cli + ['--sia_prediction', 'polar_direct']).symmetric_residual_flow is False
    assert saved_config_value({}, 'symmetric_residual_flow') is False


def test_roles_fold_mean_and_resume(tmp_path, paired_data):
    table, train, roles, receipt, stats = paired_data
    assert symmetric_residual_roles(table.iloc[::-1], train[::-1]) == (roles, receipt)
    assert receipt['center']['patients'] == 5 and receipt['distribution']['patients'] == 2
    assert receipt['center']['eyes'] + receipt['distribution']['eyes'] == len(train)
    for name in ('center', 'distribution'):
        assert set(receipt[name]) == {'patients', 'eyes', 'membership_sha256'}
        assert len(receipt[name]['membership_sha256']) == 64
    assert set(roles) == set(train)
    for label in (0, 20, 40, 60):
        assert roles[label] == roles[label + 1]
    with pytest.raises(ValueError, match='split across outer partitions'):
        symmetric_residual_roles(table, train[1:])

    args = get_args(flow_cli(tmp_path))
    assert fit_symmetric_residual_reference(args, table, train, stats) == roles
    assert normalization_record(stats)['symmetric_residual_roles'] == receipt
    assert stats['image']['scale'] == 25.
    assert stats['clinical']['std'] == [2.] * 4 and stats['sia']['std'] == [.5, .6]
    mean_change = np.asarray(stats['image']['mean_change'])
    np.testing.assert_allclose(mean_change[1:, :], 2. / 25.)
    np.testing.assert_array_equal(mean_change[0, :2], [0., 0.])
    assert fit_symmetric_residual_reference(args, table, train, stats, resume=True) == roles
    stats['image']['mean_change'][1][1] = 0.
    with pytest.raises(ValueError, match='center training mean change differs'):
        fit_symmetric_residual_reference(args, table, train, stats, resume=True)


class RoleModel(JointFlowMatching):
    uses_preoperative_mask = True
    uses_symmetric_residual_flow = True

    def __init__(self):
        super().__init__(None, None, [0., 0.], [1., 1.])
        self.center = torch.nn.Linear(4, 1)
        self.residual = torch.nn.Linear(4, 1)
        self.seen = []

    def forward(self, pre, post, sia_vector, clinical, mask, pre_mask, center_role):
        assert center_role.dtype == torch.bool and center_role.shape == (len(pre),)
        assert mask[:, :, 0, 1].sum() == 0 and pre_mask[:, :, 0, 1].sum() == len(pre)
        self.seen.extend(center_role.tolist())
        center = self.center(clinical[center_role]).square().mean() if center_role.any() else pre.new_zeros(())
        residual = (self.residual(clinical[~center_role]).square().mean()
                    if (~center_role).any() else pre.new_zeros(()))
        return dict(loss=center + residual, loss_center_image=center, loss_residual=residual)


def test_one_training_pass_with_independent_gradient_clipping(tmp_path, paired_data, monkeypatch):
    table, train, roles, _, stats = paired_data
    args = get_args(flow_cli(tmp_path))
    device = torch.device('cpu')
    dataset = make_dataset(args, table, train, stats, training=True, center_roles=roles)
    val = make_dataset(args, table, [70], stats)
    test = make_dataset(args, table, [80], stats)
    assert 'center_role' not in val[0] and 'center_role' not in test[0]
    with pytest.raises(ValueError, match='training-only'):
        make_dataset(args, table, [70], stats, center_roles=roles)
    model = RoleModel()
    clip = torch.nn.utils.clip_grad_norm_
    clipped = []

    def observe_clip(parameters, *args, **kwargs):
        clipped.append(tuple(map(id, parameters)))
        return clip(parameters, *args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, 'clip_grad_norm_', observe_clip)
    loader = make_loader(dataset, args, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    losses = train_one_epoch(model, loader, optimizer, device)
    assert model.seen == [roles[label] for label in train]
    assert clipped == [tuple(map(id, branch.parameters())) for branch in (model.center, model.residual)] * len(loader)
    assert set(losses) == {'loss', 'loss_center_image', 'loss_residual'}


def test_selected_checkpoint_evaluation_and_preoperative_only_prediction(tmp_path, paired_data):
    torch.set_num_threads(1)
    table, train, _, _, stats = paired_data
    args = get_args(flow_cli(tmp_path))
    fit_symmetric_residual_reference(args, table, train, stats)
    model = build_model(args, stats).eval()
    checkpoint = tmp_path / 'best_image.pth'
    torch.save(dict(pipeline_version=PIPELINE_VERSION, config=vars(args), stats=stats,
                    model=model.state_dict(), ema=None), checkpoint)
    restored, config, frozen_stats, device = load_checkpoint(checkpoint, 'cpu', cpu_threads=1)
    val = make_dataset(args, table, [70], stats)
    val_batch = next(iter(make_loader(val, args, device)))
    expected = sample_batch(model, val_batch, args, device)
    # Selection/readback uses only the preoperative fields for prediction in either partition.
    pre_only = {key: val_batch[key] for key in ('input', 'condition', 'mask_pre', 'label')}
    actual = sample_batch(restored, pre_only, config, device)
    for key in ('pred', 'sia', 'sia_vector'):
        torch.testing.assert_close(actual[key], expected[key])
    for partition, label in (('val', 70), ('test', 80)):
        dataset = make_dataset(config, table, [label], frozen_stats)
        archive = tmp_path / partition
        config.save_predictions = True
        metrics = evaluate(restored, make_loader(dataset, config, device), device, config, frozen_stats,
                           archive, partition=partition)
        assert all(np.isfinite(metrics[name]) for name in ('PSNR', 'SSIM', 'RMSE', 'MAE', 'SIA_MAE', 'Vector_RMSE'))
        assert any(key.endswith('_MAE_deg') and np.isfinite(value) for key, value in metrics.items())
        receipt = json.loads((archive / 'evaluation.json').read_text(encoding='utf-8'))
        assert (receipt['partition'], receipt['point_ode_steps'], receipt['steps']) == (partition, 0, config.sample_steps)
        assert receipt['solver'] == config.ode_solver
        saved = np.load(archive / '000000_pred_raw.npy')
        assert np.isnan(saved[0, 0]) and np.isfinite(saved[0, 1])
    pre_path = tmp_path / 'raw' / 'FRONT' / '70_pre.npy'
    single, arrays = predict_case(restored, config, frozen_stats, device, pre_path, [1.] * 4, seed=100)
    assert single['point_estimator'] == 'deterministic center'
    np.testing.assert_allclose([single['pred_delta_X'], single['pred_delta_Y']], expected['sia_vector'][0])
    raw = expected['pred'][0, 0].numpy() * 25. + 35.
    valid = arrays['pre_valid_mask']
    np.testing.assert_allclose(arrays['post_prediction_raw'][valid], raw[valid])
    with pytest.raises(ValueError, match='one deterministic center'):
        predict_case(restored, config, frozen_stats, device, pre_path, [1.] * 4, samples=2)
