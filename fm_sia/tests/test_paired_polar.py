"""Independent pair values and slopes, axis seam, partition isolation and remote update."""

from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cddpm'))
import train
from case_context import CASE_FIELDS
from dataloader import feature_stats
from model.paired_polar import paired_polar_loss, training_groups
from model.polar_sia import periodic_axis_loss
from predict import load_checkpoint, predict_case


def test_edges_and_gradients_with_missing_neighbours():
    radius = torch.tensor([.5, .3, .8, .6, .06, .25], dtype=torch.float64)
    # Two eyes of one person and two close axes on opposite sides of the axial seam.
    phase = torch.deg2rad(radius.new_tensor([358., 2., -54., 67., 120., 8.]))
    groups = torch.tensor([4, 4, 2, 5, 1, 5])
    target = radius[:, None] * torch.stack([phase.cos(), phase.sin()], 1)
    prediction = (.8 * radius + .18).requires_grad_()
    direction = (phase + radius.new_tensor([.1, -.2, .3, -.5, .7, -.42])).requires_grad_()

    def by_hand(err, use, score):
        # Start with point terms. Spend part of each endpoint only on permitted pairs.
        v = sum(score(err[i]) for i in range(use.numel()))
        for i, j in combinations(range(use.numel()), 2):
            if groups[use[i]] != groups[use[j]]:
                v = v + (score(err[i] - err[j]) - score(err[i]) - score(err[j])) / (2 * (len(use) - 1))
        return v / len(use)

    stable = torch.where(radius >= .1)[0]
    expected = (by_hand(prediction - radius, torch.arange(6), torch.abs),
                by_hand((direction - phase)[stable], stable, lambda x: 2 * (x/2).sin().square()))
    actual = paired_polar_loss(prediction, direction, target, groups, 1., .1)
    torch.testing.assert_close(actual, expected)
    grads = torch.autograd.grad(sum(actual), (prediction, direction))
    torch.testing.assert_close(grads, torch.autograd.grad(sum(expected), (prediction, direction)))
    assert grads[1][4] == 0
    assert grads[0].abs().max() <= 1/6 + 1e-12 and grads[1].abs().max() <= 1/5 + 1e-12
    wrapped = direction + (groups % 2).to(direction) * (2 * np.pi)
    torch.testing.assert_close(actual, paired_polar_loss(prediction, wrapped, target, groups, 1., .1),
                               rtol=1e-6, atol=1e-7)
    perm = torch.tensor([4, 0, 3, 5, 1, 2])
    torch.testing.assert_close(actual, paired_polar_loss(prediction[perm], direction[perm], target[perm],
                                                        groups[perm], 1., .1))


def test_single_patient_and_zero_or_one_stable_target():
    magnitude = torch.tensor([.2, .45])
    phase = torch.tensor([.27, -.33], requires_grad=True)
    for x, y, ids in [(.3, .4, [1, 1]), (.1, .02, [1, 2]), (0., .03, [1, 2])]:
        target = torch.tensor([[x, 0.], [0., y]])
        radial, axis = paired_polar_loss(magnitude, phase, target, torch.tensor(ids), 1., .1)
        # Magnitude still uses both eyes when one or both axes fall below the threshold.
        e = magnitude - target.norm(dim=1)
        expected = e.abs().mean() if ids[0] == ids[1] else .25 * (e.abs().sum() + (e[0] - e[1]).abs())
        torch.testing.assert_close(radial, expected)
        torch.testing.assert_close(axis, periodic_axis_loss(phase, target, .1))
    assert axis == 0 and torch.autograd.grad(axis, phase)[0].count_nonzero() == 0


def test_patient_bootstrap_against_explicit_eye_pairs():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'research/detail_metrics'))
    from paired_polar_scores import score_fold

    radii = np.array([.5, .7, .03, .32, .44])
    axis = np.array([179., 55., 85., 104., 1.])
    amplitude = np.array([.4, .6, .05, .17, .8])
    direction = np.array([1., 90., 5., 12., 179.])

    def vector(length, degrees):
        a = np.radians(2 * degrees)
        return length[:, None] * np.column_stack((np.cos(a), np.sin(a)))

    groups = np.array([0, 0, 1, 2, 3])
    draws = np.array([[1, 1, 1, 1], [2, 0, 1, 1]])
    truth, p = vector(radii, axis), vector(amplitude, direction)
    scores, totals = score_fold(groups, truth, [p, truth], draws)
    assert totals == dict(radial_pairs=9, stable_pairs=5)
    for b, sample in enumerate(draws):
        pair_errors, angle_errors = [], []
        for i, j in combinations(np.repeat(np.arange(len(groups)), sample[groups]), 2):
            if groups[i] != groups[j]:
                pair_errors.append(abs((amplitude[i] - amplitude[j]) - (radii[i] - radii[j])))
                if min(radii[i], radii[j]) >= .1:
                    d = direction[i] - direction[j] - axis[i] + axis[j]
                    angle_errors.append(abs((d + 90) % 180 - 90))
        np.testing.assert_allclose(scores['pair_radius_MAE'][b], [np.mean(pair_errors), 0.], atol=1e-12)
        np.testing.assert_allclose(scores['pair_axis_MAE_deg'][b], [np.mean(angle_errors), 0.], atol=1e-12)
        expected = np.mean(1 - np.cos(np.radians(2 * np.array(angle_errors))))
        np.testing.assert_allclose(scores['pair_axis_cosine_loss'][b], [expected, 0.], atol=1e-12)
    missing, _ = score_fold(groups, truth, [p*0], draws)
    np.testing.assert_allclose(missing['pair_axis_MAE_deg'], 90.)


def test_pair_update_and_pre_only_reload(tmp_path):
    torch.set_num_threads(1)
    train.seed_everything(93, strict=True)
    root = tmp_path/'data'
    front = root/'raw/FRONT'
    front.mkdir(parents=True)
    y, x = np.mgrid[-70:71, -70:71]
    rows = []
    for j in range(10):
        values = [42 + 3*j, .3 + j*.11, 43. + np.cos(j), 515. + j*j]
        row = dict(label_index=j, delta_front_X=.12 + .03*j, delta_front_Y=.2*np.sin(j),
                   **dict(zip(CASE_FIELDS, values)))
        for t in ('pre', 'post'):
            row[t+'_PATIENT_PatientID'] = str(max(j, 1))
            for key in ('LastName', 'FirstName', 'DateOfBirth'):
                row[t+'_PATIENT_'+key] = None
        rows.append(row)
        valid = (x*x + y*y < (44+j)**2) & ((x != j) | (y > 21))
        img = 44 + .015*x + .09*np.cos(.1*y + j) + .25*np.sin(.12*x)
        np.save(front/f'{j}_pre.npy', img * valid)
        np.save(front/f'{j}_post.npy', (img + .3) * valid)
    df = pd.DataFrame(rows)
    flags = ['--model','fm_sia','--data_root',str(root),'--excel_path',str(root/'book'),'--conditions',*CASE_FIELDS,
             '--sia_prediction','polar_direct','--image_backbone','power_change_fno','--mean_change_reference',
             '--image_loss_units','diopter','--fusion_method','film','--lambda_sia','2','--device','cpu',
             '--fno_modes','6','6','--fno_hidden_channels','8','--fno_layers','2','--strict_determinism',
             '--invalid_zero','--save_predictions','--curvature_flow','local','--paired_polar_loss']
    args = train.get_args(flags)
    training = list(range(8))
    stats = dict(clinical=feature_stats(df, training, CASE_FIELDS),
                 image=dict(minimum=40., maximum=50., scale=10., mean_change=np.full((128,128),.01).tolist()),
                 sia=train.fit_sia_stats(args, df, training))
    refs = training_groups(df, training)
    assert set(refs) == set(training) and refs[0] == refs[1] and refs[0] != refs[2]
    with pytest.raises(ValueError, match='spans'):
        training_groups(df, training[1:])
    dataset = train.make_dataset(args, df, training, stats, training=True, references=refs)
    batch = torch.utils.data.default_collate([dataset[j] for j in range(3)])
    val = train.make_dataset(args, df, [8, 9], stats)
    query = torch.utils.data.default_collate([val[1]])
    assert 'training_reference' not in query
    parent_args = train.get_args(flags[:-1])
    assert 'paired_polar_loss' not in train.run_config(parent_args)
    train.seed_everything(93, strict=True)
    parent = train.build_model(parent_args, stats)
    train.seed_everything(93, strict=True)
    model, cpu = train.build_model(args, stats), torch.device('cpu')
    with pytest.raises(ValueError, match='patient group'):
        train.forward_batch(model.train(), query, cpu)
    first = train.sample_batch(model.eval(), query, args, cpu)
    base = train.sample_batch(parent.eval(), query, parent_args, cpu)
    for key in ('pred', 'sia_vector', 'sia'):
        torch.testing.assert_close(first[key], base[key], rtol=0., atol=0.)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scores = train.train_one_epoch(model, [batch], optimizer, cpu, balancer=train.build_task_balancer(args,model,cpu))
    assert np.isfinite(scores['loss'])
    for part in (model.condition_encoder, model.unet.fno, model.sia_readout):
        assert any(optimizer.state[p].get('exp_avg', torch.zeros(1)).abs().sum() > 0 for p in part.parameters())
    point = train.sample_batch(model.eval(), query, args, cpu)
    masked = dict(query, target=torch.full_like(query['target'],torch.nan), mask_post=torch.zeros_like(query['mask_post']),
                  sia_vector=torch.full_like(query['sia_vector'], torch.nan))
    check = train.sample_batch(model, masked, args, cpu)
    for key in ('pred', 'sia_vector', 'sia'):
        torch.testing.assert_close(point[key], check[key])
    dest = tmp_path/'val'
    train.evaluate(model, [query], cpu, args, stats, dest, partition='val')
    checkpoint = tmp_path/'selected.pth'
    try:
        torch.save(dict(pipeline_version=train.PIPELINE_VERSION, config=train.run_config(args),
                        model=model.state_dict(), stats=stats, ema=None),checkpoint)
        restored, config, state, _ = load_checkpoint(checkpoint, 'cpu', cpu_threads=1)
    finally:
        checkpoint.unlink(missing_ok=True)
    _, arrays = predict_case(restored, config, state, cpu, front/'9_pre.npy', values)
    np.testing.assert_allclose(arrays['post_prediction_raw'], np.load(dest/'000000_pred_raw.npy'), atol=2e-5)
    np.testing.assert_allclose(arrays['sia_vector_samples'][0], point['sia_vector'][0].numpy(), atol=2e-5)
