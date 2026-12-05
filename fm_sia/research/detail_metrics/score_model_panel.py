"""Recompute frozen image metrics on matched archived folds; CPU and read-only inputs."""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy.stats import rankdata, spearmanr
from threadpoolctl import threadpool_limits
import torch

from dataloader import read_raw_map
from metrics import MetricAccumulator
from paired_metrics import paired_statistics, summarize_statistics
from pair_assignment_adjusted import nuisance_direction, orthogonal_shape, summarize
from patient_cv import _labels_and_groups, _validate_splits


NAMES = ('cGAN','MCPTP','DDPM','DDIM','BBDM','FM','FNO','FM-SIA','012','066','067')
CONTROLS = ('pre_plus_mean','persistence','constant_post')
IMAGE_KEYS = ('PSNR','SSIM','RMSE','MAE')
RANK_KEYS = {'PSNR':1,'SSIM':1,'residual_skill':1,'highpass_rmse_D':-1,'adjusted_accuracy':1}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive_path(run, number, partition):
    base = run/f'fold_{number:02d}'
    selection_path = base/'best_selection.json'
    epoch = read(selection_path)['epoch'] if selection_path.is_file() else None
    if partition == 'test':
        location = base/'test_results/best'
        expected = location/'metrics.json'
        return location, epoch, (read(expected) if expected.is_file() else None), 'frozen_test_best'
    primary = base/'validation_results/best'
    if primary.is_dir():
        expected = primary/'metrics.json'
        return primary, epoch, (read(expected) if expected.is_file() else None), 'validation_best'
    hp = base/'history.json'
    if hp.is_file():
        candidates = [entry for entry in read(hp) if 'validation' in entry]
        if candidates:
            best = min(candidates,key=lambda row:row['validation']['MAE'])
            epoch = best['epoch']
            return base/f'val_results/epoch_{epoch:04d}', epoch, best['validation'], 'original_MAE_selected_epoch'
    return primary, epoch, None, 'unavailable'


def load_archive(run, fold, partition, common):
    location, epoch, expected, provenance = archive_path(run,fold['fold'],partition)
    expected = {key:expected[key] for key in IMAGE_KEYS} if expected and set(IMAGE_KEYS) <= expected.keys() else None
    labels = sorted(fold['val' if partition == 'validation' else 'test'])
    raw = list(location.glob('*_pred_raw.npy'))
    coverage = dict(provenance=provenance, epoch=epoch, cases_required=len(labels), raw_prediction_files=len(raw),
                    archived_metrics=expected, included=False)
    if len(raw) != len(labels):
        coverage['archive_files_by_extension'] = {ext:len(list(location.glob('*'+ext))) for ext in ('.npy','.npz','.png','.csv')}
        coverage['reason'] = 'raw_power_prediction_count_mismatch'
        return coverage,None
    csv_path, evaluation_path = location/'predictions.csv', location/'evaluation.json'
    if not csv_path.is_file() or not evaluation_path.is_file():
        coverage['reason'] = 'missing_prediction_index_or_partition_marker'
        return coverage,None
    evaluation = read(evaluation_path)
    expected_partition = 'val' if partition == 'validation' else 'test'
    coverage['archive_partition'] = evaluation.get('partition')
    if evaluation.get('partition') != expected_partition or evaluation.get('samples') != len(labels):
        coverage['reason'] = 'partition_marker_or_sample_count_mismatch'
        return coverage,None
    rows = pd.read_csv(csv_path)
    if (not {'label_index','sample_index'} <= set(rows) or rows.label_index.duplicated().any()
            or rows.sample_index.duplicated().any() or not pd.api.types.is_integer_dtype(rows.sample_index)
            or set(rows.label_index) != set(labels) or set(rows.sample_index) != set(range(len(labels)))):
        coverage['reason'] = 'archive_index_does_not_match_frozen_cases'
        return coverage,None
    stack = []
    stamps = hashlib.sha256()
    for sample in rows.sort_values('label_index').sample_index:
        candidate = location/f'{int(sample):06d}_pred_raw.npy'
        if not candidate.is_file():
            coverage['reason'] = 'missing_indexed_power_prediction'
            return coverage,None
        values = np.load(candidate,allow_pickle=False).squeeze().astype(np.float64)
        if values.shape != (128,128):
            coverage['reason'] = 'prediction_grid_mismatch'
            return coverage,None
        stack.append(values)
    predictions = np.stack(stack)
    missing = int((common & ~np.isfinite(predictions)).sum())
    if missing:
        coverage.update(reason='nonfinite_on_common_score_pixels', missing_common_pixels=missing)
        return coverage,None
    # Fingerprint canonical numeric predictions on scoring support, independent of container formatting.
    stamps.update(np.ascontiguousarray(predictions[common],dtype='<f8').tobytes())
    coverage.update(included=True, compared_pixels=int(common.sum()), power_sha256=stamps.hexdigest())
    return coverage,predictions


def load_observations(dataset,labels):
    images = []
    for phase in ('pre','post'):
        images.append(np.stack([read_raw_map(dataset,'FRONT',label,phase,128,False)[0] for label in labels]).astype(np.float64))
    return (*images, np.isfinite(images[0]), np.isfinite(images[1]))


def references(dataset,fold):
    pre,post,pre_mask,post_mask = load_observations(dataset,fold['train'])
    minimum,maximum = min(pre[pre_mask].min(),post[post_mask].min()),max(pre[pre_mask].max(),post[post_mask].max())
    scale = float(maximum-minimum)
    common = pre_mask & post_mask
    delta = np.where(common,post-pre,0.).sum(axis=0)/np.maximum(common.sum(axis=0),1)
    delta = (delta / scale).astype(np.float32).astype(np.float64) * scale
    counts = post_mask.sum(axis=0)
    post_mean = np.where(post_mask,post,0.).sum(axis=0)/np.maximum(counts,1)
    covered = counts>0
    nearest = distance_transform_edt(~covered,return_distances=False,return_indices=True)
    return float(minimum), scale, delta, post_mean[tuple(nearest)], covered


def image_scores(pred,pre,post,pre_mask,post_mask,mean_change,minimum,scale):
    common = pre_mask & post_mask
    def tensor(arr, valid):
        return torch.from_numpy(np.where(valid & np.isfinite(arr),(arr-minimum)/scale,0.).astype(np.float32)[:,None])
    accumulator = MetricAccumulator(scale)
    accumulator.update(tensor(pred,pre_mask),tensor(post,post_mask),torch.from_numpy(common[:,None]))
    standard = accumulator.compute()
    detail = summarize_statistics([paired_statistics(*args) for args in
                                   zip(pred,post,pre,np.broadcast_to(mean_change,pre.shape),common,strict=True)])
    return {**{key:standard[key] for key in IMAGE_KEYS},**detail}


def calc_pairs(entries,labels,patients,eyes,pre,post,mask):
    values = np.stack(list(entries.values()))
    members, results, counts = [], [], []
    for i,j in combinations(range(len(labels)),2):
        if patients[labels[i]] == patients[labels[j]] or eyes[i] != eyes[j]:
            continue
        common = mask[i] & mask[j]
        if not common.any():
            continue
        z = pre[i,common]-pre[j,common]
        direction = nuisance_direction(z)
        measured = orthogonal_shape(post[i,common]-post[j,common]-z,direction)
        predicted = values[:,i,common]-values[:,j,common]-z
        predicted -= predicted.mean(axis=1,keepdims=True)
        if direction is not None:
            predicted -= (predicted@direction)[:,None]*direction
        results.append(np.stack(((predicted@measured)/len(z),np.mean(np.square(predicted-measured),axis=1)),axis=1))
        members.append((patients[labels[i]],patients[labels[j]]))
        counts.append(len(z))
    return (np.asarray(members),np.asarray(results),dict(pairs=len(members),pair_pixels_median=float(np.median(counts))),{})


def mean_metrics(scores):
    result = {}
    for key in scores[0]:
        values = [row[key] for row in scores]
        result[key] = (dict(mean=float(np.mean(values)),sd=float(np.std(values)))
                       if all(value is not None for value in values) else None)
    return result


def rank_summary(aggregates, learned):
    values = {name:{key:aggregates[name][key]['mean'] for key in RANK_KEYS} for name in learned}
    ranks = {key:rankdata([-direction*values[m][key] for m in learned],method='average') for key,direction in RANK_KEYS.items()}
    if len(learned) < 2:
        raise ValueError('Rank comparison requires at least two distinct complete model archives')
    association = {key:{other:float(spearmanr(ranks[key],ranks[other]).statistic) for other in RANK_KEYS} for key in RANK_KEYS}
    return dict(n=len(learned), model_ranks={m:{key:float(rank[i]) for key,rank in ranks.items()} for i,m in enumerate(learned)},
                descriptive_spearman=association)


def run(runs, dataset, partition):
    mapping = read(runs)
    if set(mapping) != set(NAMES):
        raise ValueError("Provide each prespecified model in the archive manifest")
    archives = {name: runs.parent / mapping[name][partition] for name in NAMES}
    started = time.perf_counter()
    workbook = dataset/'paired_dataset.xlsx'
    split_path = dataset/'patient_10fold_splits.json'
    table = pd.read_excel(workbook)
    labels,patients,fingerprint = _labels_and_groups(table)
    split = read(split_path)
    _validate_splits(split,labels,patients,fingerprint,42,10)
    table = table.set_index('label_index',verify_integrity=True)
    folds = split['folds'][:3]
    observed, coverage, predictions = [],{},{}
    for fold in folds:
        selected = sorted(fold['val' if partition=='validation' else 'test'])
        pre,post,pre_mask,post_mask = load_observations(dataset,selected)
        eyes = table.loc[selected,'pre_PATIENT_Eye'].str.strip().str.upper().to_numpy()
        if not np.isin(eyes,['OD','OS']).all():
            raise ValueError('Unknown frozen eye laterality')
        observed.append((selected,eyes,pre,post,pre_mask,post_mask))
    for name in NAMES:
        artifacts,datasets = [],[]
        for fold,(_,_,_,_,pre_mask,post_mask) in zip(folds,observed,strict=True):
            record,raw = load_archive(archives[name],fold,partition,pre_mask&post_mask)
            artifacts.append(record)
            datasets.append(raw)
        covered = all(row['included'] for row in artifacts)
        coverage[name] = dict(three_fold_raw=covered, folds=artifacts)
        if covered:
            current = tuple(row['power_sha256'] for row in artifacts)
            duplicate = next((other for other in predictions if current==tuple(row['power_sha256'] for row in coverage[other]['folds'])),None)
            if duplicate is None:
                predictions[name] = datasets
            else:
                coverage[name]['same_predictions_as'] = duplicate

    names = (*predictions,*CONTROLS)
    pairs, rows = [],[]
    for index,(fold,case) in enumerate(zip(folds,observed,strict=True)):
        selected,eyes,pre,post,pre_mask,post_mask = case
        minimum,scale,delta,post_mean,post_covered = references(dataset,fold)
        values = {name:predictions[name][index] for name in predictions}
        values.update(pre_plus_mean=pre+delta,persistence=pre,constant_post=np.broadcast_to(post_mean,pre.shape))
        common = pre_mask & post_mask
        scores = {name:image_scores(pred,pre,post,pre_mask,post_mask,delta,minimum,scale) for name,pred in values.items()}
        for name,m in scores.items():
            if name in predictions and coverage[name]['folds'][index]['archived_metrics']:
                expected = coverage[name]['folds'][index]['archived_metrics']
                agrees = all(np.isclose(m[key],expected[key],rtol=3e-6,atol=1e-7) for key in IMAGE_KEYS)
                coverage[name]['folds'][index]['matches_archived_image_metrics'] = bool(agrees)
                if not agrees:
                    raise ValueError(f'Archived image metrics differ for {name} in fold {fold["fold"]}')
        if abs(scores['pre_plus_mean']['residual_skill'])>1e-12:
            raise ValueError('P+M reference skill differs from zero')
        pairs.append(calc_pairs(values,selected,patients,eyes,pre,post,common))
        rows.append(dict(fold=fold['fold'], cases=len(selected), common_pixels=int(common.sum()),
                         constant_post_requiring_fill=int((common & ~post_covered).sum()),
                         minimum_D=minimum, scale_D=scale, metrics=scores))
    pair = summarize(pairs,folds,names)
    for row,pair_fold in zip(rows,pair['folds'],strict=True):
        row['adjusted_pairs'] = pair_fold['support']
        for name,m in row['metrics'].items():
            m['adjusted_accuracy'] = pair_fold['methods'][name]['accuracy']
        if any(row['metrics'][name]['adjusted_accuracy']!=.5 for name in CONTROLS):
            raise ValueError('A fixed control did not return the expected adjusted tie')
    aggregate = {name:mean_metrics([row['metrics'][name] for row in rows]) for name in names}
    for name in names:
        aggregate[name]['adjusted_accuracy']['ci95'] = pair['aggregates'][name]['accuracy']['ci95']
    return dict(status='PASS',partition=partition,model_frame=NAMES,alias={'000':'FM-SIA'},scored_models=list(predictions),
                elapsed_seconds=time.perf_counter()-started, coverage=coverage, folds=rows, aggregates=aggregate,
                rank_analysis=rank_summary(aggregate,tuple(predictions)),
                bootstrap_draws=pair['bootstrap_draws'],complete_bootstrap_draws=pair['valid_bootstrap_draws'],
                bootstrap_patients=pair['unique_patients'],bootstrap_seed=pair['bootstrap_seed'],
                workbook_sha256=digest(workbook),split_sha256=digest(split_path),method_sha256=digest(Path(__file__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True, help='JSON mapping model names to validation/test archive directories')
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--partition',choices=('validation','test'),required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        print(json.dumps(run(**vars(args)),allow_nan=False,indent=2))


if __name__=='__main__':
    main()
