"""Verify frozen selected-only reporting without training or neural inference."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch


CDDPM = Path(__file__).resolve().parents[1]/'cddpm'
sys.path.insert(0, str(CDDPM))
import test_saved_run as runner
from checkpoint_lifecycle import finalize_checkpoints, prediction_artifacts_sha256
from metrics import MetricAccumulator, axis_details
from patient_cv import _labels_and_groups


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def fixture(tmp_path, monkeypatch):
    run = tmp_path/'train'
    table = tmp_path/'table.csv'
    split = tmp_path/'split.json'
    labels = list(range(10))
    frame = pd.DataFrame(dict(label_index=labels, delta_front_X=.5, delta_front_Y=0.))
    for phase in ('pre', 'post'):
        frame[f'{phase}_PATIENT_PatientID'] = labels
        frame[f'{phase}_PATIENT_FirstName'] = 'synthetic'
        frame[f'{phase}_PATIENT_LastName'] = [f'synthetic{label}' for label in labels]
        frame[f'{phase}_PATIENT_DateOfBirth'] = '2000-01-01'
    frame.to_csv(table, index=False)
    _, _, fingerprint = _labels_and_groups(frame)
    folds = [dict(fold=index+1, train=[j for j in labels if j not in (index, (index+1)%10)],
                  val=[(index+1)%10], test=[index]) for index in labels]
    write(split, dict(version=1, seed=42, n_splits=10, dataset_fingerprint=fingerprint, folds=folds))
    config = dict(excel_path=str(table), excel_sha256=runner.sha256(table), data_root=str(tmp_path),
                  split_file=str(split), conditions=[], validation_only=True, save_checkpoints=True,
                  best_metric='MAE', k_folds=3, seed=42, cpu_threads=1, epochs=2, save_predictions=True,
                  eval_samples=1, eval_seed=2026, sample_steps=100, ode_solver='euler', model='fm_sia',
                  sia_mode='vector', sia_columns=['delta_front_X','delta_front_Y'], image_size=128,
                  input_maps=['FRONT'], output_maps=['FRONT'], reconstruction_domain='valid', invalid_zero=False)
    write(run/'config.json', config)
    stats = dict(image=dict(scale=2., minimum=4.))
    score_val = dict(PSNR=35., SSIM=.97, RMSE=.02, MAE=.015)
    write(run/'cv_summary.json', dict(reporting_partition='val', requested_folds=3, completed_folds=3,
          aggregate={}, fold_results=[dict(fold=f['fold'], sizes={p:len(f[p]) for p in ('train','val','test')},
                                          best=score_val) for f in folds[:3]]))
    checkpoints = {}
    for f in folds[:3]:
        folder = run/f"fold_{f['fold']:02d}"
        write(folder/'history.json', [dict(epoch=1,validation=score_val),
                                      dict(epoch=2,validation={**score_val,'MAE':.016})])
        write(folder/'normalization.json', stats)
        write(folder/'validation_results/best.json', score_val)
        write(folder/'best_selection.json', dict(epoch=1,metric='MAE',persisted=True))
        write(folder/'timing.json', {})
        for name in ('best','best_image','final'):
            (folder/f'{name}.pth').write_bytes(b'synthetic checkpoint' if name != 'final' else b'do not load this')
        checkpoints[folder/'best_image.pth'] = dict(pipeline_version=runner.PIPELINE_VERSION, config=config,
                                                   fold=f, epoch=0, stats=stats)
    reads, events = [], []

    def load(path, **_):
        reads.append(path.name)
        return checkpoints[path]

    def load_checkpoint(path, *_):
        checkpoint = checkpoints[path]
        return object(), argparse.Namespace(**config), checkpoint['stats'], torch.device('cpu')

    def dataset(args, frame, cases, stats):
        events.append(('loader', cases))
        return cases

    def evaluate(model, loader, device, args, stats, output=None, *, partition):
        events.append((partition, loader))
        if partition == 'val':
            return score_val
        return archive_case(output, loader[0], tmp_path)

    def unused_maps(*_):
        raise AssertionError('Selected-only runner must validate test maps through test evaluation')

    monkeypatch.setattr(runner.torch, 'load', load)
    monkeypatch.setattr(runner, 'load_checkpoint', load_checkpoint)
    monkeypatch.setattr(runner, 'evaluate', evaluate)
    monkeypatch.setattr(runner, 'make_dataset', dataset)
    monkeypatch.setattr(runner, 'make_loader', lambda ds, *_: ds)
    monkeypatch.setattr(runner, 'validate_table', lambda *_: None)
    monkeypatch.setattr(runner, 'validate_maps', unused_maps)
    monkeypatch.setattr(runner, 'write_summary', unused_maps)
    return run, reads, events


def archive_case(output, label, root):
    output.mkdir(parents=True)
    maps = root/'raw/FRONT'
    maps.mkdir(parents=True, exist_ok=True)
    valid = np.ones((128,128), dtype=bool)
    valid[:3,:4] = False
    post_valid = valid.copy()
    post_valid[5:8,5:7] = False
    pre = np.where(valid, 4.5, np.nan).astype(np.float32)
    post = np.where(post_valid, 4.75, np.nan).astype(np.float32)
    prediction = np.where(valid, 4.625, np.nan).astype(np.float32)
    np.save(maps/f'{label}_pre.npy', pre)
    np.save(maps/f'{label}_post.npy', post)
    np.save(output/'000000_pred_raw.npy', prediction)
    q, gt = np.array([[.375,.125]], dtype=np.float32), np.array([[.5,0.]], dtype=np.float32)
    amplitude = np.linalg.norm(q,axis=1)
    np.savez(output/'000000_sia_samples.npz', q=q, s=amplitude)
    axes = axis_details(q, gt)
    row = dict(label_index=label, sample_index=0, samples=1, sia_mode='vector',
               true_SIA_D=.5, pred_SIA_D=float(amplitude[0]), SIA_sample_std_D=0.,
               SIA_from_mean_vector_D=float(amplitude[0]), true_delta_X=.5, true_delta_Y=0.,
               pred_delta_X=.375, pred_delta_Y=.125, axis_gt_ge_0p1D=True,
               true_axis_deg=axes['true'][0], pred_axis_deg=axes['pred'][0], axis_error_deg=axes['error'][0])
    with (output/'predictions.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    tensor = lambda v: torch.from_numpy(np.where(np.isnan(v),0,(v-4.)/2.)[None,None])
    s = MetricAccumulator(2.)
    s.update(tensor(prediction),tensor(post),torch.from_numpy((valid & post_valid)[None,None]),
             torch.from_numpy(q),torch.from_numpy(gt),torch.from_numpy(amplitude))
    scores = s.compute()
    write(output/'metrics.json', scores)
    write(output/'evaluation.json', dict(partition='test',samples=1,valid_pixels=s.pixels,
          full_pixels=s.full_pixels,ssim_valid_images=s.ssim_count,eval_samples=1,eval_seed=2026,steps=100,solver='euler'))
    return scores


def pass_audit(out, audit):
    receipt_path = out/'selected_test_receipt.json'
    receipt = runner.read(receipt_path)
    verification = {key: value for key,value in receipt.items() if key.endswith('_sha256')}
    records = []
    for selected in receipt['checkpoints']:
        folder = out/f"fold_{selected['fold']:02d}"/'test_results/best'
        records.append(dict(fold=selected['fold'], selected_epoch=selected['epoch'],
                            checkpoint_sha256=selected['checkpoint_sha256'], metrics=runner.read(folder/'metrics.json'),
                            prediction_artifacts_sha256=prediction_artifacts_sha256(folder,1,includes_sia=True)))
    write(audit,dict(audit='PASS',schema='post065_selected_test_audit_v1',test_partition='test',
          training_seconds=0,verified_folds=[1,2,3],selected_test_receipt_sha256=runner.sha256(receipt_path),
          folds=records,**verification))


def test_selected_only_replays_validation_then_reports_and_cleans(tmp_path, monkeypatch):
    run, reads, events = fixture(tmp_path, monkeypatch)
    out, audit = tmp_path/'test', tmp_path/'audit.json'
    runner.test_run(run,out,'cpu',selected_only=True)
    modes = [event for event,_ in events]
    assert modes == ['loader','val']*3 + ['loader','test']*3
    assert reads == ['best_image.pth']*3
    assert set(runner.read(out/'cv_summary.json')['aggregate']) == {'best'}
    assert not list(out.rglob('final.json'))
    pass_audit(out, audit)
    clean = finalize_checkpoints(run,audit,'tested',out)
    assert clean['status'] == 'PASS' and not list(run.rglob('*.pth'))
    assert finalize_checkpoints(run,audit,'tested',out) == clean


def test_selected_only_mismatched_final_validation_never_builds_test_dataset(tmp_path, monkeypatch):
    run, _, events = fixture(tmp_path, monkeypatch)
    best = run/'fold_03/validation_results/best.json'
    write(best,{**runner.read(best),'MAE':.05})
    with pytest.raises(ValueError,match='validation differs'):
        runner.test_run(run,tmp_path/'test','cpu',selected_only=True)
    assert events == [('loader',[1]),('val',[1]),('loader',[2]),('val',[2])]
    assert not (tmp_path/'test').exists()


def test_selected_only_cleanup_requires_same_validation_receipt(tmp_path, monkeypatch):
    run, _, _ = fixture(tmp_path, monkeypatch)
    out, audit = tmp_path/'test', tmp_path/'audit.json'
    runner.test_run(run,out,'cpu',selected_only=True)
    pass_audit(out, audit)
    path = out/'saved_validation_verification.json'
    record = runner.read(path)
    record['checkpoints'][0]['epoch'] = 2
    write(path,record)
    with pytest.raises(ValueError,match='completion receipt differs'):
        finalize_checkpoints(run,audit,'tested',out)
    assert len(list(run.rglob('*.pth'))) == 9


def test_selected_only_cleanup_preserves_weights_if_a_prediction_changed(tmp_path, monkeypatch):
    run, _, _ = fixture(tmp_path, monkeypatch)
    out, audit = tmp_path/'test', tmp_path/'audit.json'
    runner.test_run(run,out,'cpu',selected_only=True)
    pass_audit(out, audit)
    prediction = out/'fold_03/test_results/best/000000_pred_raw.npy'
    prediction.write_bytes(b'changed after independent audit')
    with pytest.raises(ValueError,match='prediction files differ'):
        finalize_checkpoints(run,audit,'tested',out)
    assert len(list(run.rglob('*.pth'))) == 9
