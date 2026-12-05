"""Fit translated and native mean power changes on frozen training folds only."""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch


REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / subdir) for subdir in ('fm_sia/cddpm', 'scripts')]

from dataloader import center_crop, fit_image_stats, read_raw_map
from metrics import MetricAccumulator
from patient_cv import _labels_and_groups, _validate_splits

from geometry import CENTER_COLUMNS, GRID_SIZE, SPACING_MM, geometry_audit, translate
from repeats import curvature_maps, inventory


METRICS = ('PSNR', 'SSIM', 'RMSE', 'MAE', 'MAE_raw', 'RMSE_raw')
CROP_SIZE = 128
SURFACES = ('FRONT', 'BACK')
MODELS = ('persistence', 'zero_translation', 'landmark_translation')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor(values, stats=None):
    if stats is not None:
        values = (values - stats['minimum']) / stats['scale']
    return torch.from_numpy(np.where(np.isfinite(values), values, 0).astype(np.float32)[None, None])


def stats_for(fold_values):
    return {key: {'mean': float(np.mean(values)), 'std': float(np.std(values))}
            for key, values in fold_values.items()}


def quantiles(values):
    array = np.asarray(values)
    if not array.size:
        return None
    return {key: float(value) for key, value in zip(('q25', 'median', 'q75'), np.quantile(array, (.25, .5, .75)))}


def offsets_summary(offsets):
    offsets = np.asarray(offsets, dtype=float).reshape(-1, 2)
    valid = offsets[np.isfinite(offsets).all(axis=1)]
    summary = {'pairs': len(offsets), 'estimable': len(valid), 'missing': len(offsets) - len(valid),
               'eligible_fraction': float(len(valid) / len(offsets)) if len(offsets) else None}
    for unit, scale in [('mm', 1.0), ('px', 1.0 / SPACING_MM)]:
        summary[unit] = {name: quantiles(values * scale) for name, values in
                         zip(('dx', 'dy', 'norm'), (*valid.T, np.linalg.norm(valid, axis=1)))}
    return summary


def score(acc, prediction, target, mask, stats):
    acc.update(tensor(prediction, stats), tensor(target, stats), tensor(mask))


def image_metrics(acc):
    metrics = acc.compute()
    return {key: metrics[key] for key in METRICS}


def score_difference(a, b):
    return {key: a[key] - b[key] for key in METRICS}


class PairedComparison:
    """Use identical score masks for native and translated moving maps."""

    def __init__(self, stats):
        self.stats = stats
        self.zero = MetricAccumulator(stats['scale'])
        self.translated = MetricAccumulator(stats['scale'])
        self.original_pixels = 0
        self.retention = []

    def add(self, ref, moving, moved):
        ref, moving, moved = map(center_crop, (ref, moving, moved))
        original = np.isfinite(ref) & np.isfinite(moving)
        common = original & np.isfinite(moved)
        self.original_pixels += int(original.sum())
        self.retention.append(float(common.sum() / original.sum()))
        score(self.zero, moving, ref, common, self.stats)
        score(self.translated, moved, ref, common, self.stats)
        return common

    def result(self):
        if not self.retention:
            return None
        assert self.zero.pixels == self.translated.pixels
        zero, translated = image_metrics(self.zero), image_metrics(self.translated)
        return {'zero_translation': zero, 'landmark_translation': translated,
                'landmark_minus_zero': score_difference(translated, zero),
                'common_pixels': self.zero.pixels, 'original_pixels': self.original_pixels,
                'pixel_retained_fraction': self.zero.pixels / self.original_pixels,
                'per_image_retained_fraction': quantiles(self.retention)}


def landmark_check(pairs, field):
    prior, adjusted = [], []
    for first, second in pairs:
        residual = getattr(first, field) - getattr(second, field)
        delta = first.center - second.center
        if np.isfinite([*residual, *delta]).all():
            prior.append(float(np.linalg.norm(residual)))
            adjusted.append(float(np.linalg.norm(residual - delta)))
    return {'compared': len(prior), 'missing': len(pairs) - len(prior),
            'zero_translation_mm': quantiles(prior), 'landmark_translation_mm': quantiles(adjusted),
            'paired_difference_mm': quantiles(np.asarray(adjusted) - prior),
            'improved': sum(a < p for p, a in zip(prior, adjusted))}


@lru_cache(maxsize=None)
def raw(data_root, surface, label, phase):
    image, _ = read_raw_map(data_root, surface, label, phase, None, False)
    if image.shape != (GRID_SIZE, GRID_SIZE):
        raise ValueError('Unexpected native grid size')
    return image


@lru_cache(maxsize=None)
def repeat_maps(path):
    return curvature_maps(path)


def compare_repeats(pairs, stats):
    checks = {surface: PairedComparison(stats[surface]) for surface in SURFACES}
    for first, second in pairs:
        delta = first.center - second.center
        if not np.isfinite(delta).all():
            continue
        reference, moving = repeat_maps(first.path), repeat_maps(second.path)
        for surface, check in checks.items():
            check.add(reference[surface], moving[surface], translate(moving[surface], delta))
    return {'offsets': offsets_summary([a.center - b.center for a, b in pairs]),
            'gap_minutes': quantiles([(b.timestamp - a.timestamp).total_seconds() / 60 for a, b in pairs]),
            'thinnest_point': landmark_check(pairs, 'thinnest'), 'pupil_center': landmark_check(pairs, 'pupil'),
            'images': {surface: check.result() for surface, check in checks.items()}}


def fit_changes(train_labels, positions, data_root, stats):
    shape = (CROP_SIZE, CROP_SIZE)
    totals = {method: np.zeros(shape) for method in MODELS[1:]}
    support = np.zeros(shape, dtype=np.int64)
    checks = {surface: PairedComparison(stats[surface]) for surface in SURFACES}
    for label in train_labels:
        delta = positions[label][0] - positions[label][1]
        if not np.isfinite(delta).all():
            continue
        for surface, check in checks.items():
            pre, post = (raw(data_root, surface, label, phase) for phase in ('pre', 'post'))
            moved = translate(post, delta)
            mask = check.add(pre, post, moved)
            if surface == 'FRONT':
                reference = center_crop(pre)[mask].astype(np.float64)
                totals['zero_translation'][mask] += center_crop(post)[mask].astype(np.float64) - reference
                totals['landmark_translation'][mask] += center_crop(moved)[mask].astype(np.float64) - reference
                support[mask] += 1
    changes = {name: (total / np.maximum(support, 1)).astype(np.float32) for name, total in totals.items()}
    return changes, support, {surface: check.result() for surface, check in checks.items()}


def predict_from_pre(pre, changes):
    return {'persistence': pre, **{name: pre + change for name, change in changes.items()}}


def evaluate_validation(labels, data_root, changes, support, stats):
    evaluations = {method: MetricAccumulator(stats['scale']) for method in MODELS}
    zero_support_pixels = 0
    total_pixels = 0
    for label in labels:
        pre = center_crop(raw(data_root, 'FRONT', label, 'pre'))
        predictions = predict_from_pre(pre, changes)
        target = center_crop(raw(data_root, 'FRONT', label, 'post'))
        mask = np.isfinite(pre) & np.isfinite(target)
        zero_support_pixels += int((mask & (support == 0)).sum())
        total_pixels += int(mask.sum())
        for method, acc in evaluations.items():
            score(acc, predictions[method], target, mask, stats)
    assert all(acc.pixels == total_pixels and acc.samples == len(labels) for acc in evaluations.values())
    metrics = {method: image_metrics(acc) for method, acc in evaluations.items()}
    return {'samples': len(labels), 'scored_common_pixels': total_pixels,
            'scored_zero_training_support_pixels': zero_support_pixels, 'methods': metrics,
            'landmark_minus_zero': score_difference(metrics['landmark_translation'], metrics['zero_translation'])}


def run(data_root, archive_root, reference_run, protocol):
    start = time.perf_counter()
    geometry = geometry_audit()
    config_path = reference_run / 'config.json'
    config = read_json(config_path)
    excel_path = data_root / 'paired_dataset.xlsx'
    split_path = data_root / 'patient_10fold_splits.json'
    if sha256(excel_path) != config['excel_sha256']:
        raise ValueError('Dataset differs from the frozen reference')
    assert (config['image_size'], config['invalid_zero'], config['input_maps'], config['output_maps']) == (
        CROP_SIZE, False, ['FRONT'], ['FRONT'])
    frame = pd.read_excel(excel_path)
    splits = read_json(split_path)
    labels, groups, fingerprint = _labels_and_groups(frame)
    _validate_splits(splits, labels, groups, fingerprint, config['seed'], 10)
    folds = splits['folds'][:config['k_folds']]
    assert [fold['fold'] for fold in folds] == [1, 2, 3]
    center_fields = {phase: [f'{phase}_CORNEA EDGE_{field}' for field in CENTER_COLUMNS] for phase in ('pre', 'post')}
    positions = {row['label_index']: tuple(np.asarray([row[col] for col in fields], dtype=float)
                                          for fields in center_fields.values())
                 for row in frame.to_dict('records')}
    pairs, scan_counts = inventory(archive_root, frame, groups)
    print(f'CUR inventory complete; eligible repeat visits: {len(pairs)}', flush=True)
    records = []
    fold_train_groups = []
    for fold in folds:
        training_groups = {groups[label] for label in fold['train']}
        fold_train_groups.append(training_groups)
        stats = {surface: fit_image_stats(argparse.Namespace(data_root=data_root, input_maps=[surface],
                            output_maps=[surface], image_size=CROP_SIZE, invalid_zero=False), fold['train'])
                 for surface in SURFACES}
        reference = read_json(reference_run / f"fold_{fold['fold']:02d}" / 'normalization.json')['image']
        if stats['FRONT'] != reference:
            raise ValueError('Computed FRONT scale differs from the frozen 012 reference')
        repeat_pairs = [(a, b) for a, b in pairs if a.group in training_groups]
        repeat = compare_repeats(repeat_pairs, stats)
        repeat['distinct_patient_count'] = len({a.group for a, _ in repeat_pairs})
        changes, support, diagnostic = fit_changes(fold['train'], positions, data_root, stats)
        offsets = offsets_summary([positions[label][0] - positions[label][1] for label in fold['train']])
        offsets['pre_landmark_missing'] = sum(not np.isfinite(positions[label][0]).all() for label in fold['train'])
        offsets['post_landmark_missing'] = sum(not np.isfinite(positions[label][1]).all() for label in fold['train'])
        validation = evaluate_validation(fold['val'], data_root, changes, support, stats['FRONT'])
        records.append({'fold': fold['fold'], 'training_offsets': offsets, 'training_repeats': repeat,
                        'training_cross_visit_diagnostic': diagnostic,
                        'training_support_pixels': int(np.count_nonzero(support)),
                        'normalization': stats, 'validation': validation})
        print(f"Fold {fold['fold']} complete; {validation['samples']} validation pairs", flush=True)
    unique_repeats = [(a, b) for a, b in pairs if any(a.group in training for training in fold_train_groups)]
    unique_stats = compare_repeats(unique_repeats, records[0]['normalization'])
    unique_stats.update(distinct_patient_count=len({a.group for a, _ in unique_repeats}),
                        image_scale_reference='fold 1 for descriptive deduplicated repeat result')
    aggregate = {name: stats_for({key: [row['validation']['methods'][name][key] for row in records]
                                  for key in METRICS}) for name in MODELS}
    deltas = stats_for({key: [row['validation']['landmark_minus_zero'][key] for row in records] for key in METRICS})
    return {'audit': 'PASS', 'geometry': geometry, 'scan_inventory': scan_counts,
            'repeat_descriptive_deduplicated': unique_stats, 'folds': records,
            'validation_aggregate': aggregate, 'validation_landmark_minus_zero_aggregate': deltas,
            'reference_config_sha256': sha256(config_path), 'split_sha256': sha256(split_path),
            'dataset_sha256': sha256(excel_path), 'protocol_sha256': sha256(protocol),
            'source_sha256': {name: sha256(Path(__file__).with_name(name))
                              for name in ('evaluate.py', 'geometry.py', 'repeats.py')},
            'elapsed_seconds': time.perf_counter() - start, 'checkpoints_generated': 0, 'test_evaluated': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('data-root', 'archive-root', 'reference-run', 'protocol', 'results'):
        parser.add_argument(f'--{flag}', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = run(args.data_root, args.archive_root, args.reference_run, args.protocol)
    with args.results.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    main()
