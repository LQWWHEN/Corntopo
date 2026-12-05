"""Remote CPU acceptance for the supervised affine flow's fitted output span."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cddpm'))
from dataloader import feature_stats, fit_image_stats
from model.joint_function_flow import (RANK, SUPERVISED_RIDGE_PER_CASE, fit_function_stats,
                                        supervised_function_basis)
from predict import load_checkpoint, predict_case
from train import (PIPELINE_VERSION, build_model, check_args, fit_sia_stats, get_args, make_dataset,
                   normalization_record, sample_batch, saved_config_value)


CONDITIONS = ['pre_age_years', 'pre_GENERAL DATA_Cornea Front Astig',
              'pre_GENERAL DATA_K Max (Front)', 'pre_GENERAL DATA_Pachy Min']


def _analytic_check():
    signal = np.array([-1., -1., 1., 1.])
    unrelated = np.array([-1., 1., -1., 1.])
    features = np.column_stack((11 + signal, 1e-12 * unrelated, np.ones(4)))
    residual = np.column_stack((3 + 2 * signal, 7 + 50 * unrelated))
    basis, spectrum = supervised_function_basis(features, residual, rank=1)
    standardized = np.column_stack((signal, np.zeros((4, 2))))
    centered = residual - residual.mean(0)
    gram = standardized.T @ standardized + SUPERVISED_RIDGE_PER_CASE * len(signal) * np.eye(3)
    cross = standardized.T @ centered
    explained_gram = cross.T @ np.linalg.solve(gram, cross)
    np.testing.assert_allclose(basis.T @ np.diag(spectrum**2) @ basis, explained_gram, atol=1e-12)
    # The high-variance output is orthogonal to the preoperative feature space.
    assert np.var(centered[:, 1]) > np.var(centered[:, 0])
    np.testing.assert_allclose(basis.T @ basis, np.diag([1, 0]), atol=1e-12)


def _write_pairs(folder, count):
    rng = np.random.default_rng(70)
    rows = []
    residual_inputs = []
    for label in range(count):
        pre = (42 + rng.normal(size=(8, 8))).repeat(16, 0).repeat(16, 1).astype(np.float32)
        delta = rng.normal(scale=.12, size=(8, 8)).repeat(16, 0).repeat(16, 1).astype(np.float32)
        post = pre + delta
        pre[0, 0] = np.nan
        post[0, 1] = np.nan
        post[8:10, label:label + 3] = np.nan
        np.save(folder / f'{label}_pre.npy', pre)
        np.save(folder / f'{label}_post.npy', post)
        residual_inputs.append((pre, post))
        values = dict(zip(CONDITIONS, (55 + label, .9 + .04 * label, 43 + .2 * label, 510 + (3 * label) % 9)))
        rows.append(dict(label_index=label, delta_front_X=.2 + .01 * label, delta_front_Y=-.25, **values))
    return pd.DataFrame(rows), residual_inputs


def test_supervised_function_basis_contract(tmp_path):
    torch.set_num_threads(1)
    _analytic_check()
    args = get_args(['--excel_path', 'synthetic.xlsx', '--data_root', str(tmp_path),
                     '--image_backbone', 'joint_function_flow', '--affine_function_flow',
                     '--supervised_function_basis', '--fusion_method', 'concat',
                     '--conditions', *CONDITIONS, '--sample_steps', '2'])
    args.affine_function_flow = False
    with pytest.raises(ValueError, match='requires the affine joint function flow'):
        check_args(args)
    args.affine_function_flow = True
    assert saved_config_value({}, 'supervised_function_basis') is False

    folder = tmp_path / 'raw' / 'FRONT'
    folder.mkdir(parents=True)
    heldout = RANK + 3
    frame, pair_maps = _write_pairs(folder, heldout + 1)
    training = list(range(heldout))
    stats = dict(image=fit_image_stats(args, training), clinical=feature_stats(frame, training, args.conditions),
                 sia=fit_sia_stats(args, frame, training))

    def fit():
        return fit_function_stats(args, training, stats['image'], dataframe=frame, clinical_stats=stats['clinical'])

    fitted = fit()
    stats['function_flow'] = fitted
    receipt = normalization_record(stats)['function_flow']
    assert 'basis' not in receipt
    assert receipt['basis_kind'] == 'supervised_ridge'
    assert receipt['supervised_ridge_penalty'] == SUPERVISED_RIDGE_PER_CASE * len(training)
    assert len(receipt['supervised_singular_values']) == RANK
    mean = np.asarray(fitted['mean_change'], dtype=np.float32)
    residuals = np.stack([np.where(np.isfinite(pre) & np.isfinite(post),
                                   (post - pre) / stats['image']['scale'] - mean, 0).ravel()
                          for pre, post in pair_maps[:heldout]]).astype(np.float64)
    basis = np.asarray(fitted['basis'], dtype=np.float64)
    np.testing.assert_array_equal(basis[:, :2], 0)
    energy = np.square(residuals @ basis.T).sum(0) / np.square(residuals).sum()
    np.testing.assert_allclose(receipt['training_energy_fraction'], energy, atol=1e-12)

    # Neither a large held-out image change nor held-out clinical data can move the frozen basis.
    heldout_post = folder / f'{heldout}_post.npy'
    np.save(heldout_post, pair_maps[heldout][1] + 20.)
    frame.loc[frame.label_index == heldout, CONDITIONS[0]] += 30
    assert normalization_record({**stats, 'function_flow': fit()})['function_flow'] == receipt

    model = build_model(args, stats).eval()
    dataset = make_dataset(args, frame, [heldout], stats)
    batch = torch.utils.data.default_collate([dataset[0]])
    expected = sample_batch(model, batch, args, 'cpu')
    checkpoint = tmp_path / 'selected.pth'
    try:
        torch.save(dict(pipeline_version=PIPELINE_VERSION, config=vars(args), stats=stats,
                        model=model.state_dict(), ema=None), checkpoint)
        restored, config, restored_stats, device = load_checkpoint(checkpoint)
        assert config.supervised_function_basis
        assert normalization_record(restored_stats) == normalization_record(stats)
        for key, value in sample_batch(restored, batch, config, device).items():
            torch.testing.assert_close(value, expected[key])
        row = frame.loc[frame.label_index == heldout, CONDITIONS].iloc[0]
        result, images = predict_case(restored, config, restored_stats, device, folder / f'{heldout}_pre.npy', row)
        valid = batch['mask_pre'][0, 0].bool().numpy()
        raw = expected['pred'][0, 0].numpy() * stats['image']['scale'] + stats['image']['minimum']
        np.testing.assert_allclose(images['post_prediction_raw'][valid], raw[valid], atol=1e-6)
        assert abs(result['pred_SIA_D'] - expected['sia'][0].item()) < 1e-6

        # A historical 068 checkpoint has neither the switch nor supervised metadata.
        legacy_config = {key: value for key, value in vars(args).items() if key != 'supervised_function_basis'}
        legacy_fit = {key: value for key, value in fitted.items()
                      if key not in ('basis_kind', 'supervised_ridge_per_case', 'supervised_ridge_penalty',
                                     'supervised_singular_values')}
        torch.save(dict(pipeline_version=PIPELINE_VERSION, config=legacy_config,
                        stats={**stats, 'function_flow': legacy_fit},
                        model=model.state_dict(), ema=None), checkpoint)
        _, legacy_args, legacy_stats, _ = load_checkpoint(checkpoint)
        assert not getattr(legacy_args, 'supervised_function_basis', False)
        assert set(normalization_record(legacy_stats)['function_flow']) == {
            'sha256', 'rank', 'training_energy_fraction'}
    finally:
        checkpoint.unlink(missing_ok=True)
