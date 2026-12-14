"""Score saved FRONT arrays against a training-fold reference."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'cddpm'))
from dataloader import fit_mean_power_change, read_raw_map
from metrics import MetricAccumulator
from paired_metrics import paired_statistics, summarize_statistics
from patient_cv import _labels_and_groups, _validate_splits


IMAGE_KEYS = ('PSNR', 'SSIM', 'RMSE', 'MAE')
PARTITIONS = {'validation': ('val', 'validation_results'), 'test': ('test', 'test_results')}


def read_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs(split_file, data_root, run):
    config_path = run / 'config.json'
    config = read_json(config_path) if config_path.is_file() else read_json(run / 'cv_summary.json')['config']
    if config.get('input_maps') != ['FRONT'] or config.get('output_maps') != ['FRONT']:
        raise ValueError('Expected a single-channel FRONT run')
    excel = data_root / 'paired_dataset.xlsx'
    hashes = dict(excel_sha256=digest(excel), split_sha256=digest(split_file))
    for key, actual in hashes.items():
        if config.get(key) is not None and config[key] != actual:
            raise ValueError(f'Input {key} does not match the saved run')
    patients = pd.read_excel(excel)
    labels, groups, fingerprint = _labels_and_groups(patients)
    splits = read_json(split_file)
    _validate_splits(splits, labels, groups, fingerprint, config['seed'], splits['n_splits'])
    count = config['k_folds']
    if not 1 <= count <= len(splits['folds']):
        raise ValueError('Saved run fold count is outside the frozen split')
    args = SimpleNamespace(data_root=data_root, image_size=config['image_size'],
                           invalid_zero=config['invalid_zero'],
                           center_split_patients=patients if config.get('symmetric_residual_flow') else None)
    return config, args, splits['folds'][:count], hashes


def training_reference(normalization, train_labels, args, expects_saved=False):
    """Verify the internal template and return the common full-fold reference in diopters."""
    scale = normalization['scale']
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid saved training image scale')
    rebuilt = np.asarray(fit_mean_power_change(args, train_labels, scale), dtype=np.float32)
    saved = normalization.get('mean_change')
    if saved is None and expects_saved:
        raise ValueError('Saved normalization is missing the configured mean change reference')
    if saved is not None:
        saved = np.asarray(saved, dtype=np.float32)
        expected = rebuilt
        if getattr(args, 'center_split_patients', None) is not None:
            from patient_cv import symmetric_residual_roles
            roles, _ = symmetric_residual_roles(args.center_split_patients, train_labels)
            center = [label for label in train_labels if roles[label]]
            expected = np.asarray(fit_mean_power_change(args, center, scale), dtype=np.float32)
        if not np.array_equal(saved, expected):
            raise ValueError('Saved mean change map does not match its designated training patients')
    return rebuilt.astype(np.float64) * scale, saved is not None


def pairs_for_fold(folder, fold, args, partition='validation'):
    """Yield each predicted image and its pair from the explicit frozen partition."""
    split_key, _ = PARTITIONS[partition]
    rows = pd.read_csv(folder / 'predictions.csv')
    if rows['label_index'].duplicated().any() or set(rows['label_index']) != set(fold[split_key]):
        raise ValueError(f'Fold {fold["fold"]} prediction labels do not match frozen {partition} labels')
    indices = rows['sample_index']
    if not pd.api.types.is_integer_dtype(indices) or indices.duplicated().any() or (indices < 0).any():
        raise ValueError(f'Fold {fold["fold"]} requires unique nonnegative integer sample indices')
    for label, sample in rows[['label_index', 'sample_index']].sort_values('label_index').itertuples(index=False, name=None):
        pre, pre_valid = read_raw_map(args.data_root, 'FRONT', label, 'pre', args.image_size, args.invalid_zero)
        post, post_valid = read_raw_map(args.data_root, 'FRONT', label, 'post', args.image_size, args.invalid_zero)
        pred = np.load(folder / f'{sample:06d}_pred_raw.npy', allow_pickle=False).squeeze()
        if pred.shape != pre.shape:
            raise ValueError(f'Fold {fold["fold"]} raw prediction is not an aligned FRONT image')
        yield pred, pre, post, pre_valid, post_valid


def normalized_tensor(image, valid, normalization):
    value = np.where(valid, (image - normalization['minimum']) / normalization['scale'], 0)
    return torch.from_numpy(value.astype(np.float32))[None, None]


def score_image_control(folder, fold, args, partition, reference, normalization, valid_pixels, name):
    """Recompute same-weight image scores before temporary weights are released."""
    if name not in ('no_exchange', 'isotropic', 'no_screen'):
        raise ValueError('Unknown image control')
    manifest = folder / 'predictions.csv'
    records = pd.read_csv(manifest, dtype={name + '_sha256': str}).sort_values('label_index')
    labels = sorted(fold[PARTITIONS[partition][0]])
    if records['label_index'].tolist() != labels or sorted(records['sample_index']) != list(range(len(labels))):
        raise ValueError('Control files are not aligned with the selected predictions')
    fingerprint = hashlib.sha256()
    accumulator = MetricAccumulator()
    scores = []
    for row in records.itertuples(index=False):
        path = folder / f'{row.sample_index:06d}_{name}_raw.npy'
        checksum = digest(path)
        if checksum != getattr(row, name + '_sha256'):
            raise ValueError('Image control digest differs from its prediction record')
        fingerprint.update(path.name.encode('ascii'))
        fingerprint.update(bytes.fromhex(checksum))
        image = np.load(path, allow_pickle=False)
        pre, seen = read_raw_map(args.data_root, 'FRONT', row.label_index, 'pre', args.image_size, args.invalid_zero)
        post, target = read_raw_map(args.data_root, 'FRONT', row.label_index, 'post', args.image_size, args.invalid_zero)
        if image.shape != pre.shape or not np.array_equal(np.isfinite(image), seen) or not np.isnan(image[~seen]).all():
            raise ValueError('The image control must retain the observed preoperative field')
        common = seen & target
        accumulator.update(normalized_tensor(image, seen, normalization),
                           normalized_tensor(post, target, normalization), torch.from_numpy(common)[None, None])
        scores.append(paired_statistics(image, post, pre, reference, common))
    if accumulator.pixels != valid_pixels:
        raise ValueError('Paired predictions and controls cover different apertures')
    metrics = summarize_statistics(scores)
    values = accumulator.compute()
    metrics.update({key: values[key] for key in IMAGE_KEYS})
    metrics.update(reference_sse_D2=sum(row['residual_target_ss'] for row in scores),
                   prediction_sse_D2=sum(row['error_ss'] for row in scores))
    return dict(metrics=metrics, valid_pixels=valid_pixels, images=len(labels),
                predictions_sha256=digest(manifest), controls_sha256=fingerprint.hexdigest())


def score_exchange_control(folder, fold, args, partition, reference, normalization, valid_pixels):
    return score_image_control(folder, fold, args, partition, reference, normalization, valid_pixels, 'no_exchange')


def fixed_ridge_scores(manifest):
    """Preserve the matched clinical control in the same selected-prediction audit."""
    from metrics import axis_metrics
    data = pd.read_csv(manifest).sort_values('label_index')
    q = data[['fixed_ridge_delta_X_D', 'fixed_ridge_delta_Y_D']].to_numpy(dtype=np.float64)
    truth = data[['true_delta_X', 'true_delta_Y']].to_numpy(dtype=np.float64)
    error = np.linalg.norm(q, axis=1) - np.linalg.norm(truth, axis=1)
    metrics = dict(SIA_MAE=float(np.mean(np.abs(error))), SIA_RMSE=float(np.sqrt(np.mean(error**2))),
                   Vector_RMSE=float(np.sqrt(np.mean(np.sum((q-truth)**2, axis=1)))), **axis_metrics(q, truth))
    return dict(metrics=metrics, cases=len(data), predictions_sha256=digest(manifest))


def score_fold(run, fold, args, expects_saved, partition='validation', reference_run=None, *,
               exchange=False, patient_ridge=False, screened=False):
    base = run / f'fold_{fold["fold"]:02d}'
    _, directory = PARTITIONS[partition]
    results = base / directory
    archive = read_json(results / 'best.json')
    normalization = read_json(base / 'normalization.json')['image']
    if reference_run is None:
        reference, matched = training_reference(normalization, fold['train'], args, expects_saved)
    else:
        original = read_json(reference_run / base.name / 'normalization.json')['image']
        if original != normalization:
            raise ValueError('Test normalization differs from the original training fold')
        saved = np.asarray(original['mean_change'], dtype=np.float32)
        scale = original['scale']
        if saved.shape != (args.image_size, args.image_size) or not np.isfinite(saved).all() or not (0 < scale < np.inf):
            raise ValueError('Expected a finite native mean-change template and positive training scale')
        reference, matched = saved.astype(np.float64) * scale, True
    accumulator = MetricAccumulator()
    scores = []
    for pred, pre, post, pre_valid, post_valid in pairs_for_fold(results / 'best', fold, args, partition):
        valid = pre_valid & post_valid
        scores.append(paired_statistics(pred, post, pre, reference, valid))
        accumulator.update(normalized_tensor(pred, pre_valid, normalization),
                           normalized_tensor(post, post_valid, normalization),
                           torch.from_numpy(valid)[None, None])
    standard = accumulator.compute()
    for key in IMAGE_KEYS:
        if not np.isclose(standard[key], archive[key], rtol=3e-6, atol=1e-7):
            raise ValueError(f'Fold {fold["fold"]} recomputed {key} does not match its archived {partition} metric')
    metrics = summarize_statistics(scores)
    metrics.update({key: standard[key] for key in IMAGE_KEYS})
    metrics.update(reference_sse_D2=sum(row['residual_target_ss'] for row in scores),
                   prediction_sse_D2=sum(row['error_ss'] for row in scores))
    report = dict(fold=fold['fold'], train_n=len(fold['train']), **{f'{partition}_n': len(scores)},
                  valid_pixels=accumulator.pixels, saved_reference_verified=matched, metrics=metrics)
    if exchange:
        report['no_exchange'] = score_exchange_control(results / 'best', fold, args, partition, reference,
                                                       normalization, accumulator.pixels)
    if screened:
        for name in ('isotropic', 'no_screen'):
            report[name] = score_image_control(results / 'best', fold, args, partition, reference,
                                               normalization, accumulator.pixels, name)
    if patient_ridge:
        report['fixed_ridge'] = fixed_ridge_scores(results / 'best' / 'predictions.csv')
    return report


def evaluate(split_file, data_root, run, partition='validation', reference_run=None):
    config, args, folds, hashes = load_inputs(split_file, data_root, run)
    if reference_run is not None:
        if partition != 'test' or not config.get('mean_change_reference') or args.center_split_patients is not None:
            raise ValueError('A saved full-training-fold reference is required for this Test readback')
        receipt = read_json(run / 'selected_test_receipt.json')
        if (receipt.get('status') != 'PASS' or receipt.get('partition') != 'test'
                or receipt.get('frozen_split_sha256') != hashes['split_sha256']
                or receipt.get('train_config_sha256') != digest(reference_run / 'config.json')):
            raise ValueError('Test receipt does not bind the supplied original training run')
    reports = [score_fold(run, fold, args, config.get('mean_change_reference', False), partition, reference_run,
                          exchange=config.get('curvature_flow') == 'exchange',
                          screened=config.get('curvature_flow') == 'screened',
                          patient_ridge=(config.get('patient_ridge_readout', False)
                                         or config.get('split_kernel_readout', False)))
               for fold in folds]
    aggregate = {}
    for key in reports[0]['metrics']:
        values = [row['metrics'][key] for row in reports if row['metrics'][key] is not None]
        if len(values) == len(reports):
            aggregate[key] = dict(mean=float(np.mean(values)), sd=float(np.std(values)))
        else:
            aggregate[key] = dict(mean=None, sd=None)
    return dict(partition=partition, highpass_sigma_px=2.0, folds=reports, aggregates=aggregate, **hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-file', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--partition', choices=PARTITIONS, default='validation')
    parser.add_argument('--reference-run', type=Path, help='Read the verified full-fold template from the original selected training run')
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(evaluate(args.split_file, args.data_root, args.run, args.partition, args.reference_run), allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
