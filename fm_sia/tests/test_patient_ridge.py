"""Independent patient deletion, penalized regression and end-to-end checks."""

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
from model.patient_ridge import (BLOCKS, WIDTH, PatientRidge, descriptors, fit_patient_ridge,
                                 ring_basis, sufficient_stats)
from predict import load_checkpoint, predict_case


def test_deleted_support_matches_independent_least_squares():
    torch.set_num_threads(1)
    torch.manual_seed(89)
    x = torch.randn(14, WIDTH, dtype=torch.float64)
    patients = np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 7, 8, 9, 10, 11])
    q = torch.randn(14, 2, dtype=x.dtype)
    q[2] = 0.
    q[8] = .01
    total, support = sufficient_stats(x, q, patients)
    assert total[0, 0, 0] == 12 and total[1, 0, 0] == 11
    assert torch.equal(support[0], support[1])
    changed = q.clone()
    changed[1] = torch.tensor([.03, .01])
    new_total, dropped = sufficient_stats(x, changed, patients)
    assert not torch.equal(total, new_total)
    assert torch.equal(dropped[:2], support[:2])
    assert not torch.equal(dropped[2], support[2])
    head = PatientRidge(dict(center=[0.] * WIDTH, scale=[1.] * WIDTH, normal=total.tolist()))
    raw = torch.randn(3, 2, 4, dtype=x.dtype, requires_grad=True)
    v, mag, phase = head.solve(x[:3], raw, support[:3])
    for i in range(3):
        r = np.linalg.norm(q.numpy(), axis=1)
        outcomes = []
        for task in (0, 1):
            keep = patients != patients[i]
            if task:
                keep &= r >= .1
            group = patients[keep]
            weight = np.array([(1 / (len(np.unique(group)) * sum(group == item))) ** .5 for item in group])
            b = q.numpy()[keep] / r[keep, None] if task else np.sqrt(r[keep, None])
            slopes = np.array(BLOCKS) / 4 * 16 ** np.tanh(raw[i, task].detach().numpy())
            penalty = np.diag(np.r_[0., np.sqrt(np.repeat(slopes, BLOCKS))])
            augmented = np.column_stack([np.ones(len(group)), x[keep].numpy()])
            matrix = np.vstack([augmented * weight[:, None], penalty])
            target = np.vstack([b * weight[:, None], np.zeros((WIDTH+1, b.shape[1]))])
            coeff = np.linalg.lstsq(matrix, target, rcond=None)[0]
            outcomes.append(np.r_[1., x[i].numpy()] @ coeff)
        expected = max(0., outcomes[0][0])**2 * outcomes[1] / np.linalg.norm(outcomes[1])
        np.testing.assert_allclose(v[i].detach(), expected, rtol=1e-9, atol=1e-10)
    grad = torch.autograd.grad((mag + torch.sin(phase)).sum(), raw)[0]
    assert torch.isfinite(grad).all() and (grad.abs().sum((0, 2)) > 0).all()
    rotated = torch.stack((-q[:, 1], q[:, 0]), dim=1)
    _, rotated_support = sufficient_stats(x, rotated, patients)
    v2, m2, _ = head.solve(x[:3], raw, rotated_support[:3])
    torch.testing.assert_close(mag, m2)
    torch.testing.assert_close(v2, torch.stack((-v[:, 1], v[:, 0]), dim=1))


def test_aperture_separation_and_axis_order():
    torch.set_num_threads(1)
    y, x = torch.meshgrid(torch.arange(128) - 64, torch.arange(128) - 64, indexing='ij')
    image = torch.full((1, 1, 128, 128), 3., dtype=torch.float64)
    mask = ((x < 4) | (y > 0))[None, None]
    clinical = torch.zeros(1, 4)
    fixed = descriptors(torch.where(mask, image, torch.nan), mask, clinical, ring_basis())[0]
    torch.testing.assert_close(fixed[4:7], image.new_full((3,), 3.))
    torch.testing.assert_close(fixed[7:13], image.new_zeros(6))
    assert (fixed[13::3] < 1.).all()
    oblique = image - (x*y).double()
    measured = descriptors(oblique, torch.ones_like(mask), clinical, ring_basis())[0]
    assert (measured[8:13:2] > 0).all() and measured[7:13:2].abs().max() < 1e-9


def test_joint_ridge_update_and_selected_readout(tmp_path):
    torch.set_num_threads(1)
    train.seed_everything(89, strict=True)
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
             '--invalid_zero','--save_predictions','--curvature_flow','local','--patient_ridge_readout']
    args = train.get_args(flags)
    training = list(range(8))
    stats = dict(clinical=feature_stats(df, training, CASE_FIELDS),
                 image=dict(minimum=40., maximum=50., scale=10., mean_change=np.full((128,128),.01).tolist()),
                 sia=train.fit_sia_stats(args, df, training))
    fitted, refs = fit_patient_ridge(args, df, training, stats['image'], stats['clinical'])
    stats['patient_ridge'] = fitted
    assert set(train.normalization_record(stats)['patient_ridge']) == {'sha256'}
    assert np.array_equal(refs[0], refs[1])
    altered = df.copy()
    altered.loc[9, 'delta_front_X'] = 1000.
    assert fit_patient_ridge(args, altered, training, stats['image'], stats['clinical'])[0] == fitted
    altered.loc[1, 'delta_front_X'] = 1000.
    changed, refs2 = fit_patient_ridge(args, altered, training, stats['image'], stats['clinical'])
    assert fitted != changed and np.array_equal(refs2[0], refs[0]) and np.array_equal(refs2[1], refs[1])
    with pytest.raises(ValueError, match='spans'):
        fit_patient_ridge(args, df, training[1:], stats['image'], stats['clinical'])
    dataset = train.make_dataset(args, df, training, stats, training=True, references=refs)
    batch = torch.utils.data.default_collate([dataset[j] for j in range(3)])
    val = train.make_dataset(args, df, [8, 9], stats)
    query = torch.utils.data.default_collate([val[1]])
    model, cpu = train.build_model(args, stats), torch.device('cpu')
    with pytest.raises(ValueError, match='excluded'):
        train.forward_batch(model.train(), query, cpu)
    first = train.sample_batch(model.eval(), query, args, cpu)
    torch.testing.assert_close(first['fixed_ridge_vector'], first['sia_vector'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scores = train.train_one_epoch(model, [batch], optimizer, cpu, balancer=train.build_task_balancer(args,model,cpu))
    assert np.isfinite(scores['loss'])
    for part in (model.condition_encoder, model.unet.fno, model.sia_readout):
        assert any(optimizer.state[p].get('exp_avg', torch.zeros(1)).abs().sum() > 0 for p in part.parameters())
    point = train.sample_batch(model.eval(), query, args, cpu)
    torch.testing.assert_close(point['fixed_ridge_vector'], first['fixed_ridge_vector'])
    assert (point['sia_vector'] - point['fixed_ridge_vector']).abs().max() > 1e-7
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
    _, arrays = predict_case(restored, config, state, cpu, front/'9_pre.npy', values)
    np.testing.assert_allclose(arrays['post_prediction_raw'], np.load(dest/'000000_pred_raw.npy'), atol=2e-5)
    np.testing.assert_allclose(arrays['sia_vector_samples'][0], point['sia_vector'][0].numpy(), atol=2e-5)
