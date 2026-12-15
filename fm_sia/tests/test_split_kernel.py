"""Numerical support, patient deletion, feature sharing and compiled inference."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'cddpm'), str(ROOT / 'research' / 'individual_controls')]
import train
from case_context import CASE_FIELDS
from dataloader import feature_stats
from model.split_kernel import (RADIUS_DIM, PHASE_DIM, moments, patient_references, polar,
                                quadrature, solve_pair, fit_split_kernel)
from predict import load_checkpoint, predict_case


def test_native_columns_and_target_split():
    import json
    import limbal_frame as fixed
    import native_factors as factors

    spec = json.loads((ROOT / 'research/individual_controls/native_factors_protocol.json').read_bytes())
    rng = np.random.default_rng(90)
    images = rng.normal(size=(6, 128, 128)).astype(np.float32)
    clinical = rng.normal(size=(6, 4))
    mask = rng.random(images.shape) > .27
    images[~mask] = np.nan
    data = fixed.Inputs(images, mask, clinical, np.full((6, 3), np.nan))
    columns, _ = factors.designs(data, 12., spec)
    inputs = torch.from_numpy(images[:, None])
    observed = torch.from_numpy(mask[:, None])
    info = torch.from_numpy(clinical)
    x = moments(inputs, observed, info, quadrature())
    np.testing.assert_allclose(x[:, :RADIUS_DIM], columns['support_none'], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(x, columns['power_none'], atol=1e-12, rtol=1e-12)
    altered = moments(inputs.square(), observed, info, quadrature())
    torch.testing.assert_close(x[:, :RADIUS_DIM], altered[:, :RADIUS_DIM])
    assert not torch.equal(x, altered)


def test_joint_patient_deletion_and_gradient():
    torch.set_num_threads(1)
    torch.manual_seed(90)
    count = 14
    x = torch.randn(count, PHASE_DIM, dtype=torch.double, requires_grad=True)
    q = torch.randn(count, 2, dtype=torch.double)
    q[3] = .01
    patients = np.array([0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10])
    supports = torch.from_numpy(np.stack(patient_references(patients, q)))
    inputs = (x[:, :RADIUS_DIM], x)
    slopes = solve_pair(inputs, q, supports)
    output, mag, alpha = polar(inputs, slopes)
    for i in range(count):
        outcomes = []
        length = np.linalg.norm(q.numpy(), axis=1)
        for j, z in enumerate(inputs):
            keep = patients != patients[i]
            if j:
                keep &= length >= .1
            array = z.detach().numpy()
            centered = array[keep] - array[keep].mean(0)
            y = (q.numpy()[keep] / length[keep, None]) if j else length[keep, None]
            loc = y.mean(0) if j else np.median(y, axis=0)
            design = np.vstack([centered, np.sqrt(.2 * len(y)) * np.eye(centered.shape[1])])
            target = np.vstack([y - y.mean(0), np.zeros((centered.shape[1], y.shape[1]))])
            fit = np.linalg.lstsq(design, target, rcond=None)[0]
            outcomes.append(loc + (array[i] - array[keep].mean(0)) @ fit)
        expected = max(0., outcomes[0][0]) * outcomes[1] / np.linalg.norm(outcomes[1])
        np.testing.assert_allclose(output[i].detach(), expected, atol=1e-10, rtol=1e-10)
    altered = q.clone()
    altered[1] = torch.tensor([10., -20.])
    dropped = torch.from_numpy(np.stack(patient_references(patients, altered)))
    other = polar(inputs, solve_pair(inputs, altered, dropped))[0]
    torch.testing.assert_close(output[:2], other[:2], atol=0, rtol=0)
    assert not torch.equal(output[2:], other[2:])
    (mag[0] + alpha[0]).backward()
    assert x.grad[1].abs().sum() == 0 and x.grad[2:].abs().sum() > 0
    assert torch.isfinite(x.grad).all()
    for k, w in enumerate(solve_pair(inputs, q, None)):
        assert w.shape == ((1, 20, 1) if k == 0 else (1, 35, 2))


def test_kernel_step_and_frozen_case(tmp_path):
    exercise_kernel_step(tmp_path, joint_reweight=False)


def exercise_kernel_step(tmp_path, *, joint_reweight, paired_shape=False, aperture=False, radius_cdf=False,
                         meridian_residual=False):
    torch.set_num_threads(1)
    train.seed_everything(90, strict=True)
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
        if paired_shape:
            row['pre_PATIENT_Eye'] = ' OD ' if j < 5 else 'os'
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
             '--invalid_zero','--save_predictions','--curvature_flow','source','--split_kernel_readout']
    if joint_reweight:
        flags.append('--joint_support_reweight')
    if paired_shape:
        flags.append('--paired_shape_loss')
    if aperture:
        flags.append('--aperture_moments')
    if radius_cdf:
        flags.append('--radius_cdf')
    if meridian_residual:
        flags.append('--meridian_residual')
    args = train.get_args(flags)
    training = list(range(8))
    stats = dict(clinical=feature_stats(df, training, CASE_FIELDS),
                 image=dict(minimum=40., maximum=50., scale=10., mean_change=np.full((128,128),.01).tolist()),
                 sia=train.fit_sia_stats(args, df, training))
    cpu = torch.device('cpu')
    fitted, refs, bank = fit_split_kernel(args, df, training, stats['image'], stats['clinical'], cpu)
    stats['split_kernel'] = fitted
    assert set(fitted) == {'center', 'scale', 'support_sha256'}
    assert np.array_equal(refs[0], refs[1])
    if paired_shape:
        assert refs[0].shape == (len(training)+2,) and refs[0][-1] == 1 and refs[7][-1] == -1
    changed = df.copy()
    changed.loc[9, 'delta_front_X'] = 999.
    assert fit_split_kernel(args, changed, training, stats['image'], stats['clinical'], cpu)[0] == fitted
    with pytest.raises(ValueError, match='spans'):
        fit_split_kernel(args, df, training[1:], stats['image'], stats['clinical'], cpu)
    dataset = train.make_dataset(args, df, training, stats, training=True, references=refs)
    batch = torch.utils.data.default_collate([dataset[j] for j in range(3)])
    val = train.make_dataset(args, df, [8, 9], stats)
    query = torch.utils.data.default_collate([val[1]])
    model, cpu = train.build_model(args, stats), torch.device('cpu')
    model.training_support = bank
    if aperture:
        features = model.inputs(batch['input'], batch['mask_pre'], batch['condition'])
        torch.testing.assert_close(features, bank[0][:3], rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError, match='compiled'):
        train.sample_batch(model.eval(), query, args, cpu)
    with pytest.raises(ValueError, match='excluded'):
        train.forward_batch(model.train(), query, cpu)
    model.compile_support()
    first = train.sample_batch(model.eval(), query, args, cpu)
    if joint_reweight or radius_cdf or meridian_residual:
        assert (first['fixed_ridge_vector'] - first['sia_vector']).abs().max() > 1e-7
    else:
        torch.testing.assert_close(first['fixed_ridge_vector'], first['sia_vector'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scores = train.train_one_epoch(model, [batch], optimizer, cpu, balancer=train.build_task_balancer(args,model,cpu))
    assert np.isfinite(scores['loss'])
    for part in (model.condition_encoder, model.unet.fno, model.radial_map, model.phase_map):
        assert any(optimizer.state[p].get('exp_avg', torch.zeros(1)).abs().sum() > 0 for p in part.parameters())
    assert not model.ready.item()
    model.compile_support()
    probe = train.forward_batch(model.train(), batch, cpu)
    assert not model.ready.item()
    warps = (model.radial_map[2].weight, model.phase_map[2].weight)
    grads = torch.autograd.grad(probe['loss_image'], warps)
    assert all(g.abs().sum() > 0 and torch.isfinite(g).all() for g in grads)
    model.compile_support()
    point = train.sample_batch(model.eval(), query, args, cpu)
    if joint_reweight or radius_cdf or meridian_residual:
        control = solve_pair(model.transform(bank[0])[0], bank[1], None, frame=model.frame(bank[0], isotropic=True))
        torch.testing.assert_close(model.fixed_radius, control[0])
        torch.testing.assert_close(model.fixed_direction, control[1])
        assert (point['fixed_ridge_vector'] - first['fixed_ridge_vector']).abs().max() > 1e-7
    else:
        torch.testing.assert_close(point['fixed_ridge_vector'], first['fixed_ridge_vector'])
    assert (point['sia_vector'] - point['fixed_ridge_vector']).abs().max() > 1e-7
    if meridian_residual:
        assert model.fit_direction.shape == (1, 55, 2)
        torch.testing.assert_close(model.fit_radius, model.fixed_radius, atol=0, rtol=0)
        torch.testing.assert_close(model.fit_direction[:, :35], model.fixed_direction[:, :35], atol=0, rtol=0)
        torch.testing.assert_close(point['sia_vector'].norm(dim=-1), point['fixed_ridge_vector'].norm(dim=-1))
    if radius_cdf:
        assert model.fit_radius.shape == (1,20,31) and model.fixed_radius.shape == (1,20,1)
        torch.testing.assert_close(model.fit_direction,model.fixed_direction,atol=0,rtol=0)
        for field in ('fixed_ridge_vector','sia_vector'):
            assert point[field].norm() > 1e-6
        normalize = lambda x: x/x.norm()
        torch.testing.assert_close(normalize(point['sia_vector']),normalize(point['fixed_ridge_vector']))
    masked = dict(query, target=torch.full_like(query['target'],torch.nan), mask_post=torch.zeros_like(query['mask_post']),
                  sia_vector=torch.full_like(query['sia_vector'], torch.nan))
    check = train.sample_batch(model, masked, args, cpu)
    for key in ('pred', 'sia_vector', 'fixed_ridge_vector'):
        torch.testing.assert_close(point[key], check[key])
    dest = tmp_path/'val'
    train.evaluate(model, [query], cpu, args, stats, dest, partition='val')
    record = pd.read_csv(dest/'predictions.csv')
    saved = record[['fixed_ridge_delta_X_D','fixed_ridge_delta_Y_D']].to_numpy()
    np.testing.assert_allclose(saved, point['fixed_ridge_vector'].numpy(), atol=1e-7)
    checkpoint = tmp_path/'selected.pth'
    try:
        torch.save(dict(pipeline_version=train.PIPELINE_VERSION, config=train.run_config(args),
                        model=model.state_dict(), stats=stats, ema=None),checkpoint)
        restored, config, state, _ = load_checkpoint(checkpoint, 'cpu', cpu_threads=1)
    finally:
        checkpoint.unlink(missing_ok=True)
    assert restored.training_support is None and restored.ready.item()
    assert not any('support' in key for key in restored.state_dict())
    _, arrays = predict_case(restored, config, state, cpu, front/'9_pre.npy', values)
    np.testing.assert_allclose(arrays['post_prediction_raw'], np.load(dest/'000000_pred_raw.npy'), atol=2e-5)
    np.testing.assert_allclose(arrays['sia_vector_samples'][0], point['sia_vector'][0].numpy(), atol=2e-5)
