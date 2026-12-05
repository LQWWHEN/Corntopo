"""Measure a calibrated 3 mm optical component in frozen FRONT predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from score_saved_validation import (IMAGE_KEYS, PARTITIONS, digest, load_inputs, pairs_for_fold,
                                    read_json, read_raw_map, training_reference)
from dataloader import center_crop
from metrics import axis_metrics


NATIVE_SIZE = 141
CROP_SIZE = 128
GRID_MM = .1
RADIUS_MM = 1.5
NATIVE_VERTEX = NATIVE_SIZE // 2
CROP_VERTEX = NATIVE_VERTEX - (NATIVE_SIZE - CROP_SIZE) // 2
Q_COLUMNS = ['delta_front_X', 'delta_front_Y']


def optical_grid(size=CROP_SIZE):
    if size not in (NATIVE_SIZE, CROP_SIZE):
        raise ValueError('Expected the native or center-cropped Pentacam FRONT grid')
    vertex = NATIVE_VERTEX - (NATIVE_SIZE - size) // 2
    x = (np.arange(size) - vertex) * GRID_MM
    xx, yy = np.meshgrid(x, -x)
    radius, angle = np.hypot(xx, yy), np.arctan2(yy, xx)
    return (radius > 0) & (radius <= RADIUS_MM), np.stack((np.cos(2 * angle), np.sin(2 * angle)), axis=-1)


def optical_readout(change, valid, grid):
    """Return full-cylinder flat-axis vector in D and aperture coverage."""
    aperture, basis = grid
    if change.shape != aperture.shape or valid.shape != aperture.shape:
        raise ValueError('Power map and validity must be aligned to the optical grid')
    mask = aperture & valid.astype(bool)
    pixels = int(mask.sum())
    if pixels < 3:
        return None, pixels
    values, directions = change[mask], basis[mask]
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite power in the supplied common aperture')
    centered = directions - directions.mean(0)
    gram = centered.T @ centered / pixels
    trace = np.trace(gram)
    if trace <= 0 or np.linalg.det(gram) < .02 * trace:
        return None, pixels
    coeff, _, rank, _ = np.linalg.lstsq(np.column_stack((np.ones(pixels), directions)), values, rcond=None)
    return (-2 * coeff[1:] if rank == 3 else None), pixels


def complex_vector(vector):
    vector = np.asarray(vector)
    return vector[..., 0] + 1j * vector[..., 1]


def fit_gain(images, q):
    measured, target = complex_vector(images), complex_vector(q)
    denominator = float(np.vdot(measured, measured).real)
    if denominator <= 0:
        raise ValueError('Training crop does not identify a complex optical gain')
    return np.vdot(measured, target) / denominator


def calibrated(vector, gain):
    z = gain * complex_vector(vector)
    return np.stack((z.real, z.imag), axis=-1)


def native_map(args, label, phase):
    image, mask = read_raw_map(args.data_root, 'FRONT', label, phase, None, args.invalid_zero)
    if image.shape != (NATIVE_SIZE, NATIVE_SIZE):
        raise ValueError('Native FRONT origin is only verified for the 141-square device export')
    return center_crop(image, CROP_SIZE), center_crop(mask, CROP_SIZE)


def calibrate_fold(fold, args, clinical, normalization, grid):
    raw, q = [], []
    for label in fold['train']:
        pre, pre_valid = native_map(args, label, 'pre')
        post, post_valid = native_map(args, label, 'post')
        measured, _ = optical_readout(post.astype(float) - pre, pre_valid & post_valid, grid)
        if measured is not None:
            raw.append(measured)
            q.append(clinical.loc[label].to_numpy(float))
    if not raw or not np.isfinite(q).all():
        raise ValueError('No finite training targets for the frozen optical calibration')
    gain = fit_gain(raw, q)
    baseline, _ = training_reference(normalization, fold['train'], args)
    return gain, baseline, dict(train_n=len(fold['train']), eligible_n=len(raw),
                                gain_real=float(gain.real), gain_imag=float(gain.imag),
                                gain_magnitude=float(abs(gain)), half_phase_deg=float(np.angle(gain, deg=True) / 2))


def require_native_archive_grid(args, label):
    for phase in ('pre', 'post'):
        path = args.data_root / 'raw/FRONT' / f'{label}_{phase}.npy'
        if np.load(path, mmap_mode='r', allow_pickle=False).shape != (NATIVE_SIZE, NATIVE_SIZE):
            raise ValueError('A scored archive case is missing the verified native FRONT grid')


def archive_observations(run, fold, args, partition, clinical, grid, mean_change):
    key, directory = PARTITIONS[partition]
    archive = run / f'fold_{fold["fold"]:02d}' / directory
    best = archive / 'best'
    labels = sorted(fold[key])
    columns = ['label_index', 'pred_delta_X', 'pred_delta_Y', 'true_delta_X', 'true_delta_Y']
    rows = pd.read_csv(best / 'predictions.csv', usecols=columns).set_index('label_index', verify_integrity=True)
    rows = rows.loc[labels]
    q = clinical.loc[labels].to_numpy(float)
    qhat = rows[['pred_delta_X', 'pred_delta_Y']].to_numpy(float)
    np.testing.assert_allclose(rows[['true_delta_X', 'true_delta_Y']].to_numpy(float), q, atol=2e-7, rtol=2e-7)
    if not np.isfinite(qhat).all():
        raise ValueError('Nonfinite clinical vector in the archived predictions')
    metadata = read_json(best / 'evaluation.json')
    if metadata['partition'] != key or metadata['samples'] != len(labels):
        raise ValueError('Archived scoring metadata differs from the frozen evaluation partition')

    recorded, included, pixels = [], [], []
    for i, pair in enumerate(pairs_for_fold(best, fold, args, partition)):
        require_native_archive_grid(args, labels[i])
        pred, pre, post, pre_valid, post_valid = pair
        if not np.array_equal(np.isfinite(pred), pre_valid) or not np.isnan(pred[~pre_valid]).all():
            raise ValueError('Archived raw prediction validity differs from the source preoperative mask')
        common = pre_valid & post_valid
        truth, count = optical_readout(post.astype(float) - pre, common, grid)
        pixels.append(count)
        if truth is None:
            continue
        predicted, _ = optical_readout(pred.astype(float) - pre, common, grid)
        mean_only, _ = optical_readout(mean_change, common, grid)
        recorded.append((truth, predicted, mean_only))
        included.append(i)
    if len(pixels) != len(labels) or not recorded:
        raise ValueError('The saved fold has no scored optical apertures or is incomplete')
    vectors = np.asarray(recorded)
    declared = read_json(archive / 'best.json')
    if read_json(best / 'metrics.json') != declared:
        raise ValueError('Archived best metric records disagree')
    declared = {key: declared[key] for key in IMAGE_KEYS}
    return (vectors, q[included], qhat[included], pixels, included, declared,
            digest(best / 'predictions.csv'))


def squared_norm(vector):
    return np.square(vector).sum(axis=1)


def vector_summary(predicted, truth):
    axes = axis_metrics(predicted, truth)
    return dict(vector_RMSE_D=float(np.sqrt(squared_norm(predicted - truth).mean())),
                magnitude_MAE_D=float(np.abs(np.linalg.norm(predicted, axis=1) - np.linalg.norm(truth, axis=1)).mean()),
                **axes)


def optical_result(observations, gain, aperture_pixels):
    raw, q, qhat, pixels, included, whole_image, prediction_hash = observations
    measured, predicted, mean_only = np.moveaxis(calibrated(raw, gain), 1, 0)
    optical_error = predicted - measured
    clinical_error = qhat - q
    measured_residual = q - measured
    predicted_residual = qhat - predicted
    residual_error = predicted_residual - measured_residual
    np.testing.assert_allclose(optical_error + residual_error, clinical_error, atol=1e-12, rtol=0)
    optical_mse = float(squared_norm(optical_error).mean())
    residual_mse = float(squared_norm(residual_error).mean())
    cross_mse = float(2 * (optical_error * residual_error).sum(axis=1).mean())
    total_mse = float(squared_norm(clinical_error).mean())
    np.testing.assert_allclose(optical_mse + residual_mse + cross_mse, total_mse, atol=1e-12, rtol=0)
    baseline_sse = float(squared_norm(mean_only - measured).sum())
    prediction_sse = float(squared_norm(optical_error).sum())
    return dict(
        whole_image_archived=whole_image,
        optical_prediction_vs_measured=vector_summary(predicted, measured),
        mean_change_vs_measured=vector_summary(mean_only, measured),
        measured_vs_clinical=vector_summary(measured, q),
        predicted_clinical_vs_clinical_on_optical_cases=vector_summary(qhat, q),
        optical_reference=dict(prediction_sse_D2=prediction_sse, training_mean_change_sse_D2=baseline_sse,
                               optical_skill=1 - prediction_sse / baseline_sse if baseline_sse > 0 else None),
        clinical_error_decomposition=dict(total_mse_D2=total_mse, optical_mse_D2=optical_mse,
                                          residual_mse_D2=residual_mse, twice_inner_product_D2=cross_mse,
                                          measured_residual_rms_D=float(np.sqrt(squared_norm(measured_residual).mean())),
                                          predicted_residual_rms_D=float(np.sqrt(squared_norm(predicted_residual).mean()))),
        coverage=dict(partition_cases=len(pixels), optical_cases=len(included), aperture_pixels=aperture_pixels,
                      minimum_common_aperture_fraction=min(pixels) / aperture_pixels,
                      mean_common_aperture_fraction=float(np.mean(pixels)) / aperture_pixels),
        prediction_index_sha256=prediction_hash,
    )


def summarize(records):
    groups = ('whole_image_archived', 'optical_prediction_vs_measured', 'mean_change_vs_measured',
              'measured_vs_clinical', 'predicted_clinical_vs_clinical_on_optical_cases', 'optical_reference',
              'clinical_error_decomposition', 'coverage')
    return {group: {key: equal_folds([row[group][key] for row in records]) for key in records[0][group]}
            for group in groups}


def equal_folds(values):
    defined = [value for value in values if value is not None]
    complete = len(defined) == len(values)
    return dict(mean=float(np.mean(defined)) if complete else None,
                sd=float(np.std(defined)) if complete else None, n=len(defined))


def evaluate(run, comparison_run, partition, split_file, data_root):
    run, split_file, data_root = [path.resolve() for path in (run, split_file, data_root)]
    _, args, folds, hashes = load_inputs(split_file, data_root, run)
    archives = {'run': run}
    if comparison_run:
        comparison = comparison_run.resolve()
        _, other_args, other_folds, other_hashes = load_inputs(split_file, data_root, comparison)
        if comparison == run or vars(args) != vars(other_args) or folds != other_folds or hashes != other_hashes:
            raise ValueError('Expected two distinct archives from the same physical grid and split')
        archives['comparison'] = comparison
    if args.image_size != CROP_SIZE:
        raise ValueError('Expected the verified native 128 center crop at the archive boundary')
    clinical = pd.read_excel(data_root / 'paired_dataset.xlsx', usecols=['label_index', *Q_COLUMNS])
    clinical = clinical.set_index('label_index', verify_integrity=True)[Q_COLUMNS]
    grid = optical_grid()
    aperture_pixels = int(grid[0].sum())
    output = []
    for fold in folds:
        norms = [read_json(folder / f'fold_{fold["fold"]:02d}' / 'normalization.json')['image']
                 for folder in archives.values()]
        if any(any(other[key] != norms[0][key] for key in ('minimum', 'maximum', 'scale')) for other in norms[1:]):
            raise ValueError('Archives do not share the fold training scale')
        gain, baseline, calibration = calibrate_fold(fold, args, clinical, norms[0], grid)
        archive_results = {name: archive_observations(path, fold, args, partition, clinical, grid, baseline)
                           for name, path in archives.items()}
        if comparison_run and archive_results['run'][4] != archive_results['comparison'][4]:
            raise ValueError('Cannot compare archives on different optical coverage')
        output.append(dict(fold=fold['fold'], calibration=calibration,
                           archives={name: optical_result(data, gain, aperture_pixels)
                                     for name, data in archive_results.items()}))
    return dict(audit='PASS', method_sha256=digest(Path(__file__)), partition=partition, **hashes,
                analysis_role='secondary_descriptive', used_for_formal_selection=False,
                native_vertex=[NATIVE_VERTEX] * 2, crop_vertex=[CROP_VERTEX] * 2,
                grid_spacing_mm=GRID_MM, aperture_radius_mm=RADIUS_MM, aperture_excludes_undefined_center=True,
                reference='preoperative power plus pixelwise mean paired change from the same training fold',
                optical_axis_truth='norm of calibrated observed FRONT change >= 0.1 D',
                clinical_axis_truth='norm of device-derived clinical FRONT SIA >= 0.1 D',
                folds=output, aggregates={name: summarize([row['archives'][name] for row in output]) for name in archives})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--comparison-run', type=Path)
    parser.add_argument('--partition', choices=PARTITIONS, default='validation')
    parser.add_argument('--split-file', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        print(json.dumps(evaluate(args.run, args.comparison_run, args.partition, args.split_file, args.data_root),
                         indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
