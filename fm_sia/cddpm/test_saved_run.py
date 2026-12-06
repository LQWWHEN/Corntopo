"""Verify validation-selected checkpoints, then test all folds without retraining.

Weights remain temporary until the experiment audit calls checkpoint_lifecycle.py.
"""
import argparse
import hashlib
import json
import math
from statistics import mean, pstdev
import time
from pathlib import Path

import torch
from predict import load_checkpoint
from train import (evaluate, json_save, load_dataframe, make_dataset, make_loader,
                   write_summary, PIPELINE_VERSION)
from dataloader import validate_table, validate_maps

try:
    from train import normalization_record
except ImportError:
    # Older frozen code records the full (non-POD) normalization directly.
    def normalization_record(stats):
        return stats


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def compare_metrics(expected, actual):
    if expected.keys() != actual.keys():
        raise ValueError('Saved validation metric schema differs')
    for key, value in expected.items():
        other = actual[key]
        if value is None or other is None:
            equal = value is other
        else:
            equal = math.isclose(value, other, rel_tol=1e-6, abs_tol=1e-7)
        if not equal:
            raise ValueError(f'Saved validation differs: {key}')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def aggregate_best(results):
    aggregate = {}
    for key in results[0]['best']:
        present = [row['best'][key] for row in results if row['best'][key] is not None]
        aggregate[key] = dict(mean=mean(present) if present else None,
                              std=pstdev(present) if present else None, n=len(present))
    return aggregate


def selected_only_run(run_dir, output_dir, device):
    from patient_cv import _labels_and_groups, _validate_splits

    run, out = Path(run_dir).resolve(), Path(output_dir).resolve()
    if out == run or out.exists():
        raise FileExistsError('Choose a new output directory; training records are preserved')
    summary = read(run/'cv_summary.json')
    config_path = run/'config.json'
    config = read(config_path)
    if (summary['reporting_partition'] != 'val' or not config['validation_only']
            or not config['save_checkpoints'] or config['best_metric'] != 'MAE'):
        raise ValueError('Expected validation-only training with checkpoints selected by image MAE')
    if (config['k_folds'], summary['requested_folds'], summary['completed_folds']) != (3, 3, 3):
        raise ValueError('Expected three completed frozen training folds')
    if sha256(config['excel_path']) != config['excel_sha256']:
        raise ValueError('Dataset differs from training')
    split_path = Path(config['split_file'])
    splits = read(split_path)
    df = load_dataframe(config['excel_path'], config['conditions'])
    validate_table(df, argparse.Namespace(**config))
    labels, groups, fingerprint = _labels_and_groups(df)
    _validate_splits(splits, labels, groups, fingerprint, config['seed'], 10)
    folds = splits['folds'][:3]
    if [fold['fold'] for fold in summary['fold_results']] != [1, 2, 3]:
        raise ValueError('Validation summary contains unexpected folds')
    config_hash, split_hash = sha256(config_path), sha256(split_path)
    started = time.perf_counter()
    records = []
    # Complete all three verification reads and evaluations before opening a test map.
    for fold, original in zip(folds, summary['fold_results'], strict=True):
        number = fold['fold']
        folder = run/f'fold_{number:02d}'
        if original['sizes'] != {key: len(fold[key]) for key in ('train', 'val', 'test')}:
            raise ValueError('Validation summary sizes differ from the frozen partition')
        history = read(folder/'history.json')
        if [entry['epoch'] for entry in history] != list(range(1, config['epochs'] + 1)):
            raise ValueError('Training history is incomplete')
        best = min((entry for entry in history if 'validation' in entry),
                   key=lambda entry: entry['validation']['MAE'])
        selection = read(folder/'best_selection.json')
        if selection != {'epoch': best['epoch'], 'metric': 'MAE', 'persisted': True}:
            raise ValueError('Checkpoint selection does not match validation MAE history')
        metrics_path = folder/'validation_results/best.json'
        expected = read(metrics_path)
        compare_metrics(best['validation'], expected)
        compare_metrics(original['best'], expected)
        path = folder/'best_image.pth'
        digest = sha256(path)
        if sha256(folder/'best.pth') != digest:
            raise ValueError('Saved best alias differs from the image-selected checkpoint')
        state = torch.load(path, map_location='cpu', weights_only=False)
        if (state['pipeline_version'] != PIPELINE_VERSION or state['config'] != config or state['fold'] != fold
                or state['epoch'] + 1 != best['epoch']
                or normalization_record(state['stats']) != read(folder/'normalization.json')):
            raise ValueError('Checkpoint configuration, fold, epoch or normalization differs')
        del state
        model, args, stats, target = load_checkpoint(path, device, config['cpu_threads'])
        args.save_predictions = False
        data = make_dataset(args, df, fold['val'], stats)
        actual = evaluate(model, make_loader(data, args, target), target, args, stats, partition='val')
        compare_metrics(expected, actual)
        if sha256(path) != digest:
            raise ValueError('Image-selected checkpoint changed during validation readback')
        records.append(dict(fold=number, name='best', epoch=best['epoch'], checkpoint_file='best_image.pth',
                            checkpoint_sha256=digest, validation_metrics_sha256=sha256(metrics_path),
                            validation_metrics_compared=len(actual)))
        del model, data

    out.mkdir(parents=True)
    verification_path = out/'saved_validation_verification.json'
    json_save(verification_path, dict(status='PASS', schema='selected_best_validation_v1', partition='val',
                                     train_config_sha256=config_hash, frozen_split_sha256=split_hash,
                                     checkpoints=records))
    validation_seconds = time.perf_counter() - started
    results, test_records = [], []
    for fold, verified in zip(folds, records, strict=True):
        number = fold['fold']
        folder = run/f'fold_{number:02d}'
        dest = out/folder.name
        path = folder/verified['checkpoint_file']
        fold_started = time.perf_counter()
        if sha256(path) != verified['checkpoint_sha256']:
            raise ValueError('Checkpoint differs from the validation-verified weights')
        model, args, stats, target = load_checkpoint(path, device, config['cpu_threads'])
        args.save_predictions = True
        data = make_dataset(args, df, fold['test'], stats)
        best_dir = dest/'test_results/best'
        scores = evaluate(model, make_loader(data, args, target), target, args, stats, best_dir, partition='test')
        if config.get('clinical_mixture_endpoint', False):
            from model.clinical_mixture_endpoint import IMAGE_POINT_RULE, SIA_POINT_RULE
            evaluation = read(best_dir/'evaluation.json')
            if (evaluation.get('clinical_mixture_endpoint'), evaluation.get('point_sampling'),
                evaluation.get('SIA_point_estimator'), evaluation.get('point_ode_steps')) != (
                    True, IMAGE_POINT_RULE, SIA_POINT_RULE, 0):
                raise ValueError('Frozen Test did not use the clinical mixture marginal point protocol')
        if sha256(path) != verified['checkpoint_sha256']:
            raise ValueError('Checkpoint changed during frozen testing')
        scores_path = best_dir.parent/'best.json'
        selection_path = dest/'best_selection.json'
        json_save(scores_path, scores)
        json_save(selection_path, read(folder/'best_selection.json'))
        timing = read(folder/'timing.json')
        timing['test_only_seconds'] = time.perf_counter() - fold_started
        json_save(dest/'timing.json', timing)
        json_save(dest/'normalization.json', normalization_record(stats))
        results.append(dict(fold=number, sizes={key: len(fold[key]) for key in ('train', 'val', 'test')},
                            timing=timing, best=scores))
        test_records.append(dict(fold=number, epoch=verified['epoch'], checkpoint_sha256=verified['checkpoint_sha256'],
                                 test_metrics_sha256=sha256(scores_path), selection_sha256=sha256(selection_path),
                                 predictions_csv_sha256=sha256(best_dir/'predictions.csv'),
                                 evaluation_sha256=sha256(best_dir/'evaluation.json')))
        del model, data

    output_config = {**config, 'validation_only': False, 'save_dir': str(out), 'save_predictions': True}
    selected_summary = {**summary, 'reporting_partition': 'test', 'test_mode': 'selected_only',
                        'config': output_config, 'fold_results': results, 'aggregate': {'best': aggregate_best(results)}}
    summary_path = out/'cv_summary.json'
    json_save(summary_path, selected_summary)
    json_save(out/'phase_timing.json', dict(validation_verification_seconds=validation_seconds,
                                          total_seconds=time.perf_counter()-started, training_seconds=0,
                                          note='Fold train times come from the original training run.'))
    json_save(out/'selected_test_receipt.json', dict(status='PASS', schema='selected_best_test_v1', partition='test',
              test_summary_sha256=sha256(summary_path), validation_verification_sha256=sha256(verification_path),
              train_config_sha256=config_hash, frozen_split_sha256=split_hash, checkpoints=test_records))
    print('TEST_COMPLETE: three best image checkpoints; audit results before checkpoint cleanup')


def test_run(run_dir, output_dir, device='cuda', selected_only=False):
    if selected_only:
        return selected_only_run(run_dir, output_dir, device)
    run, out = Path(run_dir).resolve(), Path(output_dir).resolve()
    if out == run or out.exists():
        raise FileExistsError('Choose a new output directory; training records are preserved')
    summary = read(run/'cv_summary.json'); config = read(run/'config.json')
    if summary['reporting_partition'] != 'val' or not config['save_checkpoints']:
        raise ValueError('Expected a validation-only run with temporary checkpoints')
    if summary['completed_folds'] != config['k_folds']:
        raise ValueError('Training folds are incomplete')
    if hashlib.sha256(Path(config['excel_path']).read_bytes()).hexdigest() != config['excel_sha256']:
        raise ValueError('Dataset differs from training')
    frozen_folds = read(config['split_file'])['folds'][:config['k_folds']]
    if len(frozen_folds) != config['k_folds']:
        raise ValueError('Frozen folds are incomplete')
    df = load_dataframe(config['excel_path'], config['conditions'])
    validate_table(df, argparse.Namespace(**config))
    validate_maps(df, argparse.Namespace(**config))
    out.mkdir(parents=True)
    started = time.perf_counter(); checkpoints = []; results = []
    # All selected/final validation outputs must match before any test loader exists.
    for fold in frozen_folds:
        number = fold['fold']; folder = run/f'fold_{number:02d}'
        history = read(folder/'history.json')
        best_epoch = min((h for h in history if 'validation' in h),
                         key=lambda h:h['validation'][config['best_metric']])['epoch']
        for name in ('best', 'final'):
            path = folder/f'{name}.pth'
            state = torch.load(path, map_location='cpu', weights_only=False)
            epoch = best_epoch if name == 'best' else config['epochs']
            if (state['pipeline_version'] != PIPELINE_VERSION or state['config'] != config
                    or state['fold'] != fold or state['epoch']+1 != epoch
                    or normalization_record(state['stats']) != read(folder/'normalization.json')):
                raise ValueError('Checkpoint configuration, fold, epoch or normalization differs')
            if read(folder/f'{name}_selection.json')['epoch'] != epoch:
                raise ValueError('Checkpoint selection metadata differs')
            del state
            model, args, stats, target = load_checkpoint(path, device, config['cpu_threads'])
            args.save_predictions = False
            dataset = make_dataset(args, df, fold['val'], stats)
            actual = evaluate(model, make_loader(dataset,args,target), target,args,stats,
                              partition='val')
            compare_metrics(read(folder/'validation_results'/f'{name}.json'), actual)
            checkpoints.append(dict(fold=number, name=name, epoch=epoch,
                                    validation_metrics_compared=len(actual)))
            del model
    json_save(out/'saved_validation_verification.json', dict(status='PASS', checkpoints=checkpoints))
    validation_seconds = time.perf_counter()-started
    for fold in frozen_folds:
        number = fold['fold']; folder = run/f'fold_{number:02d}'; dest = out/folder.name
        fold_started = time.perf_counter(); measured = {}
        for name in ('best','final'):
            model, args, stats, target = load_checkpoint(folder/f'{name}.pth',device,config['cpu_threads'])
            args.save_predictions = True
            dataset = make_dataset(args,df,fold['test'],stats)
            measured[name] = evaluate(model,make_loader(dataset,args,target),target,args,stats,
                                      dest/'test_results'/name,partition='test')
            json_save(dest/'test_results'/f'{name}.json',measured[name])
            json_save(dest/f'{name}_selection.json',read(folder/f'{name}_selection.json'))
            del model
        timing = read(folder/'timing.json')
        timing['test_only_seconds'] = time.perf_counter()-fold_started
        json_save(dest/'timing.json',timing)
        json_save(dest/'normalization.json',normalization_record(stats))
        results.append(dict(fold=number,sizes={p:len(fold[p]) for p in ('train','val','test')},
                            timing=timing,**measured))
        args.validation_only = False; args.save_dir = str(out)
        write_summary(results,out/'cv_summary.json',args,config['split_file'])
    json_save(out/'phase_timing.json',dict(validation_verification_seconds=validation_seconds,
        total_seconds=time.perf_counter()-started, training_seconds=0,
        note='Training costs in fold timing refer to the original run; no retraining occurred'))
    print(f'TEST_COMPLETE: {len(results)} folds; audit results before checkpoint cleanup')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run_dir',required=True);p.add_argument('--output_dir',required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--selected-only', '--selected_only', dest='selected_only', action='store_true',
                   help='Test only image-MAE-selected weights after verifying all three validation folds')
    a=p.parse_args()
    test_run(a.run_dir,a.output_dir,a.device,a.selected_only)


# This is a command entry point, not a pytest test function.
test_run.__test__ = False
if __name__ == '__main__': main()
