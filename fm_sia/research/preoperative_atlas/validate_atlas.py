"""Validate a preoperative landmark-aligned change atlas without fitting a neural model."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

METHODS = ('native', 'matched_atlas', 'mismatched_atlas')
METRICS = ('PSNR', 'SSIM', 'RMSE', 'MAE', 'MAE_raw', 'RMSE_raw')
SEED = 42


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def permutations(labels, frame, patient, seed):
    rng = np.random.default_rng(seed)
    eyes = frame.loc[labels, 'pre_PATIENT_Eye'].astype(str).str.upper().str.strip().to_numpy()
    labels = np.asarray(labels)
    if not np.isin(eyes, ('OD', 'OS')).all():
        raise ValueError('Unexpected eye label')
    donor_by_label = {}
    for eye in ('OD', 'OS'):
        one_eye = labels[eyes == eye]
        groups = np.array([patient[label] for label in one_eye])
        if not len(one_eye):
            continue
        for _ in range(256):
            indices = rng.permutation(len(one_eye))
            if np.all(groups != groups[indices]):
                donor_by_label.update(zip(one_eye, one_eye[indices]))
                break
        else:
            raise ValueError(f'No cross-patient permutation for {eye}')
    if set(donor_by_label.values()) != set(labels):
        raise ValueError('Mismatched donors do not preserve the empirical offset distribution')
    return donor_by_label


def read_front(data, label, phase):
    image, valid = read_raw_map(data, 'FRONT', label, phase, image_size=None, invalid_zero=False)
    if image.shape != (GRID_SIZE, GRID_SIZE):
        raise ValueError('Expected the original 141 x 141 grid')
    return np.where(valid, image, np.nan)


def atlas_fit(labels, centers, donors, data):
    totals = np.zeros((len(METHODS), GRID_SIZE, GRID_SIZE), dtype=np.float64)
    support = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int64)
    for label in labels:
        pre = read_front(data, label, 'pre')
        post = read_front(data, label, 'post')
        delta = post.astype(np.float64) - pre
        variants = (delta, translate(delta, -centers[label]),
                    translate(delta, -centers[donors[label]]))
        common = np.logical_and.reduce([np.isfinite(item) for item in variants])
        for total, item in zip(totals, variants):
            total[common] += item[common]
        support += common
    means = np.divide(totals, support, where=support > 0, out=np.full_like(totals, np.nan))
    np.testing.assert_array_equal(np.isfinite(means), np.broadcast_to(support > 0, means.shape))
    return means, support


def predictions(pre, label, means, centers, donors):
    native = pre + np.where(np.isfinite(means[0]), means[0], 0)
    if label not in donors:
        return (native,) * len(METHODS), np.zeros(pre.shape, dtype=bool)
    matched = translate(means[1], centers[label])
    mismatched = translate(means[2], centers[donors[label]])
    support = np.isfinite(pre) & np.isfinite(means[0]) & np.isfinite(matched) & np.isfinite(mismatched)
    return (native, np.where(support, pre + matched, native),
            np.where(support, pre + mismatched, native)), support


def pack(image, stats):
    normalized = (image - stats['minimum']) / stats['scale']
    return torch.from_numpy(np.where(np.isfinite(normalized), normalized, 0).astype(np.float32)[None, None])


def validate(labels, centers, donors, data, means, stats):
    scopes = {scope: {method: MetricAccumulator(stats['scale']) for method in METHODS}
              for scope in ('matched_domain', 'all_eyes_with_fallback')}
    original_eligible_pixels = pixels_in_primary = pixels_present = missing_pixels = 0
    case_deltas = {model: {'better': 0, 'tie': 0, 'worse': 0} for model in ('native', 'mismatched_atlas')}
    for label in labels:
        before = read_front(data, label, 'pre')
        forecasts, supported = predictions(before, label, means, centers, donors)
        # No held-out target is consulted while constructing the forecasts.
        after = read_front(data, label, 'post')
        pre, post, supported = map(center_crop, (before, after, supported))
        target = pack(post, stats)
        inputs = {k: pack(center_crop(v), stats) for k, v in zip(METHODS, forecasts)}
        available = np.isfinite(pre) & np.isfinite(post)
        primary = available & supported
        if label in donors:
            if not primary.any():
                raise ValueError('Valid landmark has no common evaluation support')
            original_eligible_pixels += int(available.sum())
            pixels_in_primary += int(primary.sum())
            errors = {method: float(np.abs(tensor.numpy()[0, 0][primary].astype(np.float64) -
                                            target.numpy()[0, 0][primary].astype(np.float64)).mean())
                      for method, tensor in inputs.items()}
            for method in case_deltas:
                diff = errors['matched_atlas'] - errors[method]
                case_deltas[method]['better' if diff < 0 else 'worse' if diff > 0 else 'tie'] += 1
        else:
            missing_pixels += int(available.sum())
            assert all(torch.equal(inputs['native'], tensor) for tensor in inputs.values())
        pixels_present += int(available.sum())
        for scope, mask in [('matched_domain', primary), ('all_eyes_with_fallback', available)]:
            if not mask.any():
                continue
            roi = torch.from_numpy(mask[None, None])
            for method in METHODS:
                scopes[scope][method].update(inputs[method], target, roi)
    outputs = {}
    for scope, accumulators in scopes.items():
        count = pixels_in_primary if scope == 'matched_domain' else pixels_present
        cases = len(donors) if scope == 'matched_domain' else len(labels)
        results = {}
        for name, item in accumulators.items():
            assert item.pixels == count and item.samples == cases
            values = item.compute()
            np.testing.assert_allclose([values['MAE'], values['RMSE'], values['PSNR']],
                                       [item.absolute / count, np.sqrt(item.squared / count),
                                        -10 * np.log10(max(item.squared / count, 1e-12))],
                                       atol=1e-12, rtol=0)
            results[name] = {key: values[key] for key in METRICS}
        outputs[scope] = results
    coverage = dict(validation=len(labels), eligible=len(donors), missing=len(labels) - len(donors),
                    primary_pixels=pixels_in_primary, eligible_pixels=original_eligible_pixels,
                    all_pixels=pixels_present, missing_landmark_pixels=missing_pixels,
                    shared_fallback_pixels=pixels_present - pixels_in_primary)
    return dict(scores=outputs, coverage=coverage, primary_per_eye_mae_comparison=case_deltas)


def center_stats(labels, centers):
    lengths = np.linalg.norm([centers[label] for label in labels], axis=1)
    return dict(n=len(labels), mm_q25_median_q75=np.quantile(lengths, [0.25, 0.5, 0.75]).tolist())


def run(args):
    started = perf_counter()
    geometry = geometry_audit()
    excel = args.data_root / 'paired_dataset.xlsx'
    splitfile = args.data_root / 'patient_10fold_splits.json'
    hashes = dict(workbook_sha256=sha(excel), split_sha256=sha(splitfile),
                  script_sha256=sha(Path(__file__)), geometry_sha256=sha(Path(translate.__code__.co_filename)),
                  protocol_sha256=args.protocol_sha256)
    if (hashes['workbook_sha256'], hashes['split_sha256']) != (args.excel_sha256, args.split_sha256):
        raise ValueError('Inputs differ from the locked cohort')
    fields = [f'pre_CORNEA EDGE_{field}' for field in CENTER_COLUMNS]
    identity = [f'{side}_PATIENT_{field}' for side in ('pre', 'post')
                for field in ('PatientID', 'LastName', 'FirstName', 'DateOfBirth')]
    frame = pd.read_excel(excel, usecols=['label_index', 'pre_PATIENT_Eye', *fields, *identity])
    labels, patients, fingerprint = _labels_and_groups(frame)
    splits = json.loads(splitfile.read_text(encoding='utf-8'))
    _validate_splits(splits, labels, patients, fingerprint, SEED, 10)
    frame = frame.set_index('label_index')
    centers = {label: value for label, value in zip(labels, frame[fields].to_numpy(np.float64))
               if np.isfinite(value).all()}
    norm_args = SimpleNamespace(data_root=args.data_root, input_maps=['FRONT'], output_maps=['FRONT'],
                                image_size=128, invalid_zero=False)
    records = []
    for fold in splits['folds'][:3]:
        no = fold['fold']
        train = [label for label in fold['train'] if label in centers]
        val = [label for label in fold['val'] if label in centers]
        train_donors = permutations(train, frame, patients, SEED + no)
        val_donors = permutations(val, frame, patients, SEED + no + 100)
        stats = fit_image_stats(norm_args, fold['train'])
        means, support = atlas_fit(train, centers, train_donors, args.data_root)
        result = validate(fold['val'], centers, val_donors, args.data_root, means, stats)
        result.update(fold=no, training=dict(total=len(fold['train']), eligible=len(train),
                                             missing=len(fold['train']) - len(train),
                                             support_pixels=int((support > 0).sum()),
                                             per_pixel_count_q25_median_q75=np.quantile(support[support > 0],
                                                                                     [.25, .5, .75]).tolist()),
                      image_normalization=stats, train_offset=center_stats(train, centers),
                      val_offset=center_stats(val, centers))
        records.append(result)
        print(f'Fold {no} complete', flush=True)
    aggregate = {}
    for scope in records[0]['scores']:
        aggregate[scope] = {method: {key: summarize([row['scores'][scope][method][key] for row in records])
                                     for key in METRICS} for method in METHODS}
    return dict(partition='val', execution=dict(cpu_threads=torch.get_num_threads(),
                                                nice=os.nice(0), cuda_visible=os.getenv('CUDA_VISIBLE_DEVICES'),
                                                elapsed_seconds=perf_counter() - started),
                hashes=hashes, geometry=geometry, folds=records, aggregate=aggregate,
                generated_checkpoints=0)


def summarize(values):
    return dict(mean=float(np.mean(values)), std=float(np.std(values)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data-root', 'repo', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ('excel-sha256', 'split-sha256', 'protocol-sha256'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / 'fm_sia/cddpm'))
    sys.path.append(str(args.repo / 'fm_sia/research/translation_controls'))
    global center_crop, fit_image_stats, read_raw_map, MetricAccumulator, _labels_and_groups, _validate_splits
    global CENTER_COLUMNS, GRID_SIZE, geometry_audit, translate
    from dataloader import center_crop, fit_image_stats, read_raw_map
    from metrics import MetricAccumulator
    from patient_cv import _labels_and_groups, _validate_splits
    from geometry import CENTER_COLUMNS, GRID_SIZE, geometry_audit, translate

    if os.getenv('CUDA_VISIBLE_DEVICES') != '' or os.nice(0) < 10:
        parser.error('Run on the authorized server with CUDA_VISIBLE_DEVICES empty and nice at least 10')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        results = run(args)
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(results, output, indent=2, allow_nan=False)
        output.write('\n')


if __name__ == '__main__':
    main()
