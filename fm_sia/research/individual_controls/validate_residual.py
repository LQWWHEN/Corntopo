"""Evaluate a fixed train-fold residual model using only train/validation images."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'cddpm'))

from clinical_features import EYE_SIGN, PRE_AXIS, PRE_EYE, PRE_VECTOR, prepare_clinical_features
from dataloader import fit_image_stats, numeric_features, read_raw_map
from metrics import MetricAccumulator
from model.preop_vector_source import fit_reference
from patient_cv import _labels_and_groups, _validate_splits

BLOCK = 8
COMPONENTS = 12
PENALTY_PER_SAMPLE = 0.2
STABLE = 0.1


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_maps(args, labels, phase, stats):
    maps = [read_raw_map(args.data_root, 'FRONT', label, phase, args.image_size, args.invalid_zero)
            for label in labels]
    images, valid = (np.stack(part) for part in zip(*maps))
    return np.where(valid, (images - stats['minimum']) / stats['scale'], 0), valid


def divided_sum(total, count):
    return np.divide(total, count, out=np.zeros_like(total), where=count > 0)


def mean_delta(pre, post, valid):
    return divided_sum(np.where(valid, post - pre, 0).sum(0, dtype=np.float64), valid.sum(0))


def pooled_map(image, valid):
    n, h, w = image.shape
    shape = (n, h // BLOCK, BLOCK, w // BLOCK, BLOCK)
    count = valid.reshape(shape).sum((2, 4))
    total = image.reshape(shape).sum((2, 4), dtype=np.float64)
    return divided_sum(total, count).reshape(n, -1), count.reshape(n, -1) > 0


def feature_matrices(train_pre, val_pre, train_clinical, val_clinical):
    train_map, train_valid = pooled_map(*train_pre)
    val_map, val_valid = pooled_map(*val_pre)
    fill = divided_sum(train_map.sum(0), train_valid.sum(0))
    train_map = np.where(train_valid, train_map, fill)
    val_map = np.where(val_valid, val_map, fill)
    pcs = PCA(n_components=COMPONENTS, svd_solver='full')
    train = np.column_stack((pcs.fit_transform(train_map), train_clinical))
    val = np.column_stack((pcs.transform(val_map), val_clinical))
    center = train.mean(0)
    scale = train.std(0)
    scale[scale < 1e-8] = 1
    return (train - center) / scale, (val - center) / scale


def ridge(x, y, val):
    """Predict the centered response with a fixed per-observation L2 penalty."""
    gram = x.T @ x + len(x) * PENALTY_PER_SAMPLE * np.eye(x.shape[1])
    return val @ np.linalg.solve(gram, x.T @ y)


def predict_polar(train_x, train_q, val_x):
    magnitude = np.linalg.norm(train_q, axis=1)
    baseline_radius = np.median(magnitude)
    radius = np.maximum(0, baseline_radius + ridge(train_x, magnitude - magnitude.mean(), val_x))
    stable = magnitude >= STABLE
    directions = train_q[stable] / magnitude[stable, None]
    center_x = train_x[stable].mean(0)
    center_direction = directions.mean(0)
    direction = center_direction + ridge(train_x[stable] - center_x, directions - center_direction,
                                         val_x - center_x)
    direction_norm = np.linalg.norm(direction, axis=1)
    unit = divided_sum(direction, direction_norm[:, None])
    center_unit = center_direction / np.linalg.norm(center_direction)
    constant = np.broadcast_to(baseline_radius * center_unit, (len(val_x), 2))
    return constant, radius[:, None] * unit


def permuted_patients(eye, patient):
    """Break the patient pairing within the observed eye groups without using outcomes."""
    order = np.arange(len(eye))
    for sign in (-1, 1):
        indexes = np.flatnonzero(eye == sign)
        for shift in range(1, len(indexes)):
            donors = np.roll(indexes, shift)
            if np.all(patient[indexes] != patient[donors]):
                order[indexes] = donors
                break
        else:
            raise ValueError('No within-eye permutation without self-patient pairing')
    return order


def score(image, q, target, labels, valid, image_scale):
    image = image.astype(np.float32, copy=False)
    images = [torch.from_numpy(x[:, None]) for x in (image, target, valid)]
    targets = [torch.from_numpy(x.copy()) for x in (q, labels)] if q is not None else []
    accumulator = MetricAccumulator(image_scale)
    accumulator.update(*images, *targets)
    metrics = accumulator.compute()
    errors = image.astype(np.float64)[valid] - target.astype(np.float64)[valid]
    mse = np.square(errors).mean()
    np.testing.assert_allclose([metrics['MAE'], metrics['RMSE'], metrics['PSNR']],
                               [np.abs(errors).mean(), np.sqrt(mse), -10*np.log10(max(mse, 1e-12))],
                               atol=1e-12, rtol=0)
    return metrics


def read_sia(book, rows_by_label, labels, columns):
    selected_rows = {rows_by_label[label] for label in labels}
    frame = pd.read_excel(book, usecols=['label_index', *columns],
                          skiprows=lambda row: row != 0 and row not in selected_rows)
    return numeric_features(frame.set_index('label_index').loc[labels], columns)


def evaluate_fold(args, frame, fold, patients, reference_run, book, rows_by_label):
    train_labels, val_labels = fold['train'], fold['val']
    stats = fit_image_stats(args, train_labels)
    reference_stats = read_json(reference_run / f"fold_{fold['fold']:02d}" / 'normalization.json')
    if stats != reference_stats['image']:
        raise ValueError('Computed normalization differs from the archived reference fold')

    train_pre = read_maps(args, train_labels, 'pre', stats)
    train_post, train_valid = read_maps(args, train_labels, 'post', stats)
    train_valid &= train_pre[1]
    delta = mean_delta(train_pre[0], train_post, train_valid)
    train_residual = np.where(train_valid, train_post - train_pre[0] - delta, 0)
    train_features = numeric_features(frame.loc[train_labels], args.conditions)
    train_q = read_sia(book, rows_by_label, train_labels, args.sia_columns)

    val_pre = read_maps(args, val_labels, 'pre', stats)
    val_features = numeric_features(frame.loc[val_labels], args.conditions)
    train_x, val_x = feature_matrices(train_pre, val_pre, train_features, val_features)
    residual = ridge(train_x, train_residual.reshape(len(train_labels), -1), val_x)
    residual = residual.reshape(val_pre[0].shape)
    q_polar, q_individual = predict_polar(train_x, train_q, val_x)
    q_mean = np.broadcast_to(train_q.mean(0), q_individual.shape)

    fit = fit_reference(train_features[:, -3:-1], train_q, train_features[:, -1])
    eye = (val_features[:, -1] > 0).astype(int)
    q_064 = np.array(fit['target'])[eye] + fit['slope'] * (
        val_features[:, -3:-1] - np.array(fit['pre'])[eye])
    permutation = permuted_patients(val_features[:, -1], np.array([patients[x] for x in val_labels]))

    pre, valid_pre = val_pre
    anchor = np.where(valid_pre, pre + delta, 0)
    personal = np.where(valid_pre, anchor + residual, 0)
    mismatched = np.where(valid_pre, anchor + residual[permutation], 0)
    # Predictions above have no access to any held-out outcome or outcome mask.
    val_post, valid_post = read_maps(args, val_labels, 'post', stats)
    # CornealTopoDataset passes workbook vectors through a float32 tensor before scoring.
    q_true = read_sia(book, rows_by_label, val_labels, args.sia_columns).astype(np.float32)
    valid = valid_pre & valid_post
    predictions = {
        'persistence': (pre, None),
        'mean_delta_mean_vector': (anchor, q_mean),
        'mean_delta_polar_constant': (anchor, q_polar),
        'mean_delta_064_analytic': (anchor, q_064),
        'individual_residual': (personal, q_individual),
        'mismatched_residual': (mismatched, q_individual[permutation]),
    }
    metrics = {name: score(image, q, val_post, q_true, valid, stats['scale'])
               for name, (image, q) in predictions.items()}
    return dict(fold=fold['fold'], train=len(train_labels), validation=len(val_labels),
                valid_pixels=int(valid.sum()), pixels_without_delta_support=int((valid & ~train_valid.any(0)).sum()),
                metrics=metrics)


def aggregate(metrics):
    return {key: dict(mean=float(np.mean(items)), std=float(np.std(items)))
            for key in metrics[0]
            if None not in (items := [fold[key] for fold in metrics])}


def run(data_root, reference_run):
    config_path = reference_run / 'config.json'
    config = read_json(config_path)
    excel = data_root / 'paired_dataset.xlsx'
    split_file = data_root / 'patient_10fold_splits.json'
    excel_hash = sha256(excel)
    if excel_hash != config['excel_sha256']:
        raise ValueError('Workbook differs from the locked reference')
    if (config['k_folds'], config['image_size'], config['input_maps'], config['output_maps']) != (
            3, 128, ['FRONT'], ['FRONT']):
        raise ValueError('Expected the locked three-fold FRONT evaluation')
    args = SimpleNamespace(**(config | {'data_root': data_root,
                                       'conditions': [*config['conditions'], *PRE_VECTOR, EYE_SIGN]}))
    splits = read_json(split_file)
    identity = [f'{side}_PATIENT_{field}' for side in ('pre', 'post')
                for field in ('PatientID', 'LastName', 'FirstName', 'DateOfBirth')]
    columns = ['label_index', *identity, *config['conditions'], PRE_AXIS, PRE_EYE]
    with pd.ExcelFile(excel) as book:
        frame = pd.read_excel(book, usecols=columns)
        labels, patients, fingerprint = _labels_and_groups(frame)
        _validate_splits(splits, labels, patients, fingerprint, args.seed, 10)
        rows_by_label = {label: position for position, label in enumerate(labels, start=1)}
        frame = prepare_clinical_features(frame, args.conditions).set_index('label_index')
        folds = [evaluate_fold(args, frame, fold, patients, reference_run, book, rows_by_label)
                 for fold in splits['folds'][:3]]
    return dict(partition='val', status='completed', fitted_weights_saved=False,
                provenance=dict(reference_config_sha256=sha256(config_path), workbook_sha256=excel_hash,
                                split_sha256=sha256(split_file), source_sha256=sha256(Path(__file__))),
                protocol=dict(image_block=BLOCK, n_components=COMPONENTS,
                              l2_penalty_per_observation=PENALTY_PER_SAMPLE, stable_axis_D=STABLE,
                              features=args.conditions),
                folds=folds, aggregate={name: aggregate([fold['metrics'][name] for fold in folds])
                                        for name in folds[0]['metrics']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('data-root', 'reference-run', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=2):
        results = run(args.data_root, args.reference_run)
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(results, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
