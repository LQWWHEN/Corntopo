"""Geometry, patient exclusion, majority-mass bounds and a remote synthetic update."""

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
from model.optical_neighbours import (neighbour_loss, optical_change, optical_supervision, patient_neighbours,
                                      ring_design, training_targets)
from model.polar_sia import periodic_axis_loss
from predict import load_checkpoint, predict_case


def test_angular_fit_with_tilt_and_sector_missing():
    y, x = np.mgrid[-64:64, -64:64]
    r = np.hypot(x, y)
    angle = np.arctan2(-y, x)
    keep = ((x < 0) | (y > -3)) & (r < 31)
    pre = 42. + .01*x
    a, b = np.where(r < 15, .29, -.13), np.where(r < 15, -.4, .2)
    change = (.4 + .52*np.cos(angle) - .1*np.sin(angle)
              + a*np.cos(2*angle) + b*np.sin(2*angle))
    post = np.where(keep, pre + change, np.nan)
    post[64,64] = 2000.
    post[r >= 30] = -100.
    np.testing.assert_allclose(optical_change(pre, post, keep, ring_design()), [.29, -.4, -.13, .2], atol=1e-10)
    assert np.isnan(optical_change(pre, post, keep & (x == 0), ring_design())).all()


def test_patient_exclusion_and_rotation():
    features = np.array([[0., 0.], [0., .01], [0., .04], [.1, .1], [.02, 0.],
                         [.02, 0.], [1., .25], [.1, .5], [np.nan, np.nan]])
    groups = np.array([0, 0, 1, 2, 1, 3, 4, 5, 6])
    q = np.column_stack((np.arange(9)+.1, np.ones(9)))
    neighbours = list(patient_neighbours(features, groups))
    assert neighbours[0].tolist() == [4, 5, 3, 7, 6]
    assert not len(neighbours[-1])
    for i, index in enumerate(neighbours):
        assert groups[i] not in groups[index] and len(np.unique(groups[index])) == len(index)
    refs, report = training_targets(features, groups, q, .1)
    assert report['hard_only'] == 1 and report['near']['stable_n'] == report['all']['radial_n'] == 8
    np.testing.assert_allclose(refs[0, :, :2], q[[4, 5]])
    changed = q.copy()
    changed[:2] = 500.
    np.testing.assert_array_equal(training_targets(features, groups, changed, .1)[0][:2], refs[:2])
    rotated = features @ np.array([[0., -1.], [1., 0.]])
    np.testing.assert_array_equal(training_targets(rotated, groups, q, .1)[0], refs)


def test_hard_median_and_maximum_axis_shift():
    unit = torch.tensor([[1., 0.]], dtype=torch.float64)
    prediction = torch.tensor([.98, 1., 1.02], dtype=unit.dtype, requires_grad=True)
    # The phase with the largest shift is reached by a point mass 120 doubled degrees away.
    neighbour = unit.new_tensor([[[-5., 5.*np.sqrt(3.), 1.], [0., 0., 0.]]]).expand(3, -1, -1)
    phase = torch.full_like(prediction, np.pi/6, requires_grad=True)
    radial, axis = neighbour_loss(prediction, phase, unit.expand(3,-1), neighbour, 1., .1)
    dr, dt = torch.autograd.grad(radial + axis, (prediction, phase))
    assert dr[0] < 0 < dr[-1]
    torch.testing.assert_close(dt, torch.zeros_like(dt), atol=1e-12, rtol=0.)
    losses = [neighbour_loss(z[None], phase[:1], unit, neighbour[:1], 1., .1)[0] for z in prediction]
    assert losses[1] < min(losses[0], losses[2])
    _, wrapped = neighbour_loss(prediction, phase - 2*np.pi, unit.expand(3,-1), neighbour, 1., .1)
    torch.testing.assert_close(wrapped, axis)


def test_masked_targets_and_hard_label_fallback():
    mag = torch.tensor([.3, .5])
    phase = torch.tensor([.56, -.3], requires_grad=True)
    q = torch.tensor([[.4, .2], [.0, .05]])
    neighbours = torch.tensor([[[0., .01, 1.]], [[.4, .1, 1.]]])
    hard = neighbour_loss(mag, phase, q, neighbours*0, 1., .1)
    torch.testing.assert_close(hard[0], (mag-q.norm(dim=1)).abs().mean())
    torch.testing.assert_close(hard[1], periodic_axis_loss(phase, q, .1))
    radial, axis = neighbour_loss(mag, phase, q, neighbours, 1., .1)
    assert radial != hard[0]
    torch.testing.assert_close(axis, hard[1])
    _, empty = neighbour_loss(mag, phase, q*0., neighbours, 1., .1)
    assert empty == 0 and torch.autograd.grad(empty, phase)[0].count_nonzero() == 0


def test_training_targets_and_pre_only_reload(tmp_path):
    torch.set_num_threads(1)
    train.seed_everything(94, strict=True)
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
        if j < 8:
            change = .3 + .02*j*np.sin(2*np.arctan2(y, x))
            np.save(front/f'{j}_post.npy', (img + change) * valid)
    df = pd.DataFrame(rows)
    flags = ['--model','fm_sia','--data_root',str(root),'--excel_path',str(root/'book'),'--conditions',*CASE_FIELDS,
             '--sia_prediction','polar_direct','--image_backbone','power_change_fno','--mean_change_reference',
             '--image_loss_units','diopter','--fusion_method','film','--lambda_sia','1','--device','cpu',
             '--fno_modes','6','6','--fno_hidden_channels','8','--fno_layers','2','--strict_determinism',
             '--invalid_zero','--save_predictions','--curvature_flow','source','--optical_neighbour_loss']
    args = train.get_args(flags)
    training = list(range(8))
    stats = dict(clinical=feature_stats(df, training, CASE_FIELDS),
                 image=dict(minimum=40., maximum=50., scale=10., mean_change=np.full((128,128),.01).tolist()),
                 sia=train.fit_sia_stats(args, df, training))
    # Held-out postoperative files do not exist when the training supervision is built.
    refs, report = optical_supervision(args, df, training)
    assert report['eyes'] == 8 and report['hard_only'] == 0 and set(refs) == set(training)
    assert refs[0].shape == (2, 3)
    df.loc[8, 'delta_front_X'] = 1e4
    assert optical_supervision(args, df, training)[1] == report
    with pytest.raises(ValueError, match='spans'):
        optical_supervision(args, df, training[1:])
    np.save(front/'9_post.npy', (img + .3) * valid)
    dataset = train.make_dataset(args, df, training, stats, training=True, references=refs)
    batch = torch.utils.data.default_collate([dataset[j] for j in range(3)])
    val = train.make_dataset(args, df, [9], stats)
    query = torch.utils.data.default_collate([val[0]])
    assert 'training_reference' not in query
    parent_args = train.get_args(flags[:-1])
    assert 'optical_neighbour_loss' not in train.run_config(parent_args)
    train.seed_everything(94, strict=True)
    parent = train.build_model(parent_args, stats)
    train.seed_everything(94, strict=True)
    model, cpu = train.build_model(args, stats), torch.device('cpu')
    with pytest.raises(ValueError, match='training-only'):
        train.forward_batch(model.train(), query, cpu)
    first = train.sample_batch(model.eval(), query, args, cpu)
    base = train.sample_batch(parent.eval(), query, parent_args, cpu)
    for key in ('pred', 'sia_vector', 'sia'):
        torch.testing.assert_close(first[key], base[key], rtol=0., atol=0.)
    # Permuting the training targets must not change the predicted map or vector.
    def run(ref):
        return model(batch['input'], batch['target'], batch['sia_vector'], clinical=batch['condition'],
                     mask=batch['mask_pre']*batch['mask_post'], pre_mask=batch['mask_pre'],
                     t=torch.ones(3), training_reference=ref)
    with torch.no_grad():
        real = run(batch['training_reference'])
        changed = run(batch['training_reference']*0.)
    for key in ('q_clean', 'velocity_pred', 'loss_image'):
        torch.testing.assert_close(real[key], changed[key], rtol=0., atol=0.)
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
