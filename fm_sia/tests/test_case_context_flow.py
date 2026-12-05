"""Remote-only acceptance for complete patient exclusion and the 069 entry points."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cddpm'))
from case_context import CASE_FIELDS, MIN_PATIENTS, N_KEYS, case_context_record, fit_case_context
from dataloader import feature_stats, fit_image_stats, fit_mean_power_change
from predict import load_checkpoint, predict_case
from train import (PIPELINE_VERSION, build_model, fit_sia_stats, forward_batch, get_args, make_dataset,
                   normalization_record, sample_batch, saved_config_value)


def _fixture(tmp_path):
    args = get_args(['--excel_path', 'synthetic.xlsx', '--data_root', str(tmp_path), '--case_context_flow',
                     '--image_backbone', 'power_change_fno', '--fusion_method', 'film', '--conditions',
                     *CASE_FIELDS, '--lambda_sia', '1', '--fno_modes', '4', '4', '--fno_hidden_channels', '8',
                     '--fno_layers', '2', '--sample_steps', '2'])
    raw = tmp_path / 'raw' / 'FRONT'
    raw.mkdir(parents=True)
    row_grid, col_grid = np.indices((128, 128))
    rows = []
    for label in range(MIN_PATIENTS + 4):
        patient = max(0, label - 1)  # Labels 0 and 1 are paired eyes of one patient.
        values = dict(label_index=label, delta_front_X=.12 + label * .004,
                      delta_front_Y=.22 + label * .002)
        values.update(zip(CASE_FIELDS, (45 + label, 1 + label * .02, 42 + label * .1, 530 + label)))
        for phase in ('pre', 'post'):
            for field in ('PatientID', 'LastName', 'FirstName', 'DateOfBirth'):
                values[f'{phase}_PATIENT_{field}'] = patient if field == 'PatientID' else None
        before = (40 + .015 * row_grid + (.025 + .0006 * label) * col_grid).astype(np.float32)
        after = before + .03 * (row_grid / 128) * (label + 1)
        after[:4, :4] = np.nan
        if label in (0, 1):
            before[-1, :5] = np.nan
        np.save(raw / f'{label}_pre.npy', before)
        np.save(raw / f'{label}_post.npy', after.astype(np.float32))
        rows.append(values)
    frame = pd.DataFrame(rows)
    fold_labels = list(range(len(rows) - 1))
    stats = dict(image=fit_image_stats(args, fold_labels), clinical=feature_stats(frame, fold_labels, args.conditions),
                 sia=fit_sia_stats(args, frame, fold_labels))
    compiled, support = fit_case_context(args, frame, fold_labels, stats['image'], stats['clinical'])
    stats['case_context'] = compiled
    return args, raw, frame, fold_labels, stats, support


def _batch(dataset, index=0):
    return torch.utils.data.default_collate([dataset[index]])


def test_context_excludes_both_eyes_and_never_uses_heldout_outcome(tmp_path):
    torch.set_num_threads(1)
    args, raw, frame, labels, stats, support = _fixture(tmp_path)
    model = build_model(args, stats)
    ds = make_dataset(args, frame, labels, stats, training=True, references=support.references)
    batch = _batch(ds)
    weights = model.context_weights(batch['input'], batch['condition'], batch['mask_pre'])
    model.training_support = support
    group = batch['training_reference']
    assert group.item() == support.references[1].item()
    change, vector, seen = model.reference(weights, batch['mask_pre'], group)
    assert not seen[0, 0, 0, 0]
    # Check the compressed attention against explicit sums over all remaining eyes.
    remaining = slice(2, -1)
    direct = (weights @ support.keys[remaining].T).squeeze(0)
    expected = (direct[:, None, None] * support.changes[remaining]).sum(0)
    expected = expected / (direct[:, None, None] * support.valid[remaining]).sum(0).clamp_min(1e-8)
    torch.testing.assert_close(change[0, 0][seen[0, 0]], expected[seen[0, 0]] / stats['image']['scale'])
    direct_outcome = direct @ support.clinical_values[remaining]
    direction = direct_outcome[1:3]
    expected_q = direct_outcome[0] / direct.sum() * direction / direction.norm()
    torch.testing.assert_close(vector[0], expected_q)

    uniform = torch.full_like(weights, 1 / N_KEYS)
    unweighted, _, available = model.reference(uniform, batch['mask_pre'])
    expected_mean = torch.tensor(fit_mean_power_change(args, labels, stats['image']['scale']))
    torch.testing.assert_close(unweighted[0, 0][available[0, 0]].float(), expected_mean[available[0, 0]])
    model.stable_patient_count = MIN_PATIENTS - 1
    _, unsupported_sia, _ = model.reference(uniform, batch['mask_pre'])
    torch.testing.assert_close(unsupported_sia, torch.zeros_like(unsupported_sia))
    model.stable_patient_count = stats['case_context']['stable_patients']

    # Changing a held-out answer cannot alter the compiled training context.
    heldout = len(labels)
    original = np.load(raw / f'{heldout}_post.npy')
    np.save(raw / f'{heldout}_post.npy', original + 1)
    frame.loc[frame.label_index == heldout, 'delta_front_X'] += 2
    same_stats, _ = fit_case_context(args, frame, labels, stats['image'], stats['clinical'])
    assert case_context_record(same_stats) == case_context_record(stats['case_context'])

    # The other eye of the query patient may change the cohort aggregate, but not this query's context.
    original = np.load(raw / '1_post.npy')
    np.save(raw / '1_post.npy', original + 1)
    frame.loc[frame.label_index == 1, 'delta_front_Y'] += 1
    compiled, modified = fit_case_context(args, frame, labels, stats['image'], stats['clinical'])
    assert case_context_record(compiled) != case_context_record(stats['case_context'])
    rebuilt = build_model(args, {**stats, 'case_context': compiled})
    rebuilt.training_support = modified
    for actual, expected in zip(rebuilt.reference(weights, batch['mask_pre'], group), (change, vector, seen)):
        torch.testing.assert_close(actual, expected, rtol=1e-7, atol=1e-8)


def test_gradient_and_selected_checkpoint_round_trip(tmp_path):
    torch.set_num_threads(1)
    args, raw, frame, labels, stats, support = _fixture(tmp_path)
    model = build_model(args, stats)
    model.training_support = support
    training = make_dataset(args, frame, labels, stats, training=True, references=support.references)
    batch = torch.utils.data.default_collate([training[0], training[2]])
    mixed_groups = batch['training_reference']
    assert [len(support.patients[index]) for index in mixed_groups.tolist()] == [2, 1]
    _, _, padded_keys, _ = support.select(mixed_groups, 'cpu')
    assert padded_keys[1, 1].count_nonzero() == 0
    geometry = []
    hook = model.unet.register_forward_pre_hook(lambda _, items: geometry.append(items[2].shape[-2:]))
    try:
        losses = forward_batch(model, batch, 'cpu')
    finally:
        hook.remove()
    assert geometry == [batch['input'].shape[-2:]]
    losses['loss'].backward()
    for layer in (model.query[-1], model.spatial_context, model.sia_context, model.sia_velocity[-1]):
        assert layer.weight.grad is not None and layer.weight.grad.abs().sum() > 0
    assert set(normalization_record(stats)['case_context']) == {
        'sha256', 'keys', 'min_patients', 'patients', 'stable_patients', 'supported_pixels'}
    assert not any('training_support' in name for name in model.state_dict())
    assert saved_config_value({}, 'case_context_flow') is False

    heldout = len(labels)
    args.eval_samples = 1
    val = _batch(make_dataset(args, frame, [heldout], stats))
    args.use_ema = False
    model.eval()
    expected = sample_batch(model, val, args, 'cpu')
    checkpoint = tmp_path / 'selected.pth'
    try:
        torch.save(dict(pipeline_version=PIPELINE_VERSION, config=vars(args), stats=stats,
                        model=model.state_dict(), ema=None), checkpoint)
        restored, restored_args, restored_stats, device = load_checkpoint(checkpoint, cpu_threads=1)
        assert restored.training_support is None
        assert not any(name in restored_stats['case_context'] for name in ('references', 'changes', 'patient_by_label'))
        actual = sample_batch(restored, val, restored_args, device)
        for name in ('pred', 'sia', 'sia_vector'):
            torch.testing.assert_close(actual[name], expected[name])
        row = frame.loc[frame.label_index == heldout, CASE_FIELDS].iloc[0]
        result, arrays = predict_case(restored, restored_args, restored_stats, device,
                                      raw / f'{heldout}_pre.npy', row)
        raw_pred = expected['pred'][0, 0] * stats['image']['scale'] + stats['image']['minimum']
        np.testing.assert_allclose(arrays['post_prediction_raw'], raw_pred.numpy(), rtol=1e-6)
        np.testing.assert_allclose([result['pred_delta_X'], result['pred_delta_Y']], expected['sia_vector'][0].numpy())
        uniform = torch.full((1, N_KEYS), 1. / N_KEYS)
        anchor = sample_batch(restored, val, restored_args, device, context_weights=uniform, reference_only=True)
        assert torch.isfinite(anchor['pred']).all() and torch.isfinite(anchor['sia_vector']).all()
        with pytest.raises(ValueError, match='normalized nonnegative'):
            sample_batch(restored, val, restored_args, device, context_weights=-uniform)
    finally:
        checkpoint.unlink(missing_ok=True)
