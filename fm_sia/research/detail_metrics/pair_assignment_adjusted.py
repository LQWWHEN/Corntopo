"""Measure paired shape prediction after projecting out shared preoperative differences."""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from score_saved_validation import IMAGE_KEYS, PARTITIONS, load_inputs, normalized_tensor, pairs_for_fold
from metrics import MetricAccumulator
from patient_cv import _labels_and_groups


MODELS = ('012', '009', '010', '016')
CONTROLS = ('fixed_post', 'fixed_mean_change', 'oracle_half', 'oracle', 'oracle_one_and_half')
METHODS = (*MODELS, *CONTROLS)
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 66069
TIE_ATOL = 1e-12


def check_projection():
    z = np.array([2., -1., 2., 3., 0.])
    y = np.array([-.5, 2.1, 0., .7, 1.])
    q = nuisance_direction(z)
    measured = orthogonal_shape(y, q)
    np.testing.assert_allclose(orthogonal_shape(y + 7. * z - 5., q), measured, rtol=0, atol=1e-13)
    np.testing.assert_allclose(orthogonal_shape(-z, q), 0., rtol=0, atol=1e-13)
    np.testing.assert_allclose([measured.sum(), measured @ z], 0., rtol=0, atol=1e-13)
    assert nuisance_direction(np.ones_like(z)) is None
    assert pair_accuracies(np.array([-TIE_ATOL, 2*TIE_ATOL, -2*TIE_ATOL])).tolist() == [.5, 1., 0.]


def nuisance_direction(z):
    if np.all(z == z[0]):
        return None
    direction = z - z.mean()
    return direction / np.linalg.norm(direction)


def orthogonal_shape(values, direction):
    centered = values - values.mean()
    if direction is None:
        return centered
    return centered - (centered @ direction) * direction


def pair_values(predicted, observed):
    return float(np.mean(predicted * observed)), float(np.mean(np.square(predicted-observed)))


def pair_accuracies(margins):
    return np.where(np.abs(margins) <= TIE_ATOL, .5, (margins > 0).astype(float))


def read(path):
    return json.loads(path.read_bytes())


def path_for_model(root, model, partition):
    if model == '009':
        stage = 'det_validation' if partition == 'validation' else 'det_test'
    else:
        stage = 'train' if partition == 'validation' else 'test'
    return root / f'iteration{model}' / stage


def load_fold(run, fold, args, partition):
    key, directory = PARTITIONS[partition]
    fold_dir = run / f'fold_{fold["fold"]:02}'
    archive = fold_dir / directory / 'best'
    saved = read(archive/'evaluation.json')
    if saved['partition'] != key or saved['samples'] != len(fold[key]):
        raise ValueError('Prediction archive identifies a different partition or count')
    rows = pd.read_csv(archive/'predictions.csv')
    stamps = hashlib.sha256((archive/'predictions.csv').read_bytes())
    for name in ('evaluation.json', 'metrics.json'):
        stamps.update(hashlib.sha256((archive/name).read_bytes()).digest())
    for index in sorted(rows['sample_index']):
        stamps.update(hashlib.sha256((archive/f'{index:06d}_pred_raw.npy').read_bytes()).digest())

    normalization = read(fold_dir/'normalization.json')['image']
    accumulator = MetricAccumulator(normalization['scale'])
    prediction, preoperative, postoperative, masks = [], [], [], []
    for pred, pre, post, pre_mask, post_mask in pairs_for_fold(archive, fold, args, partition):
        if not np.array_equal(np.isfinite(pred), pre_mask):
            raise ValueError('Prediction support differs from its original preoperative map')
        valid = pre_mask & post_mask
        accumulator.update(normalized_tensor(pred, pre_mask, normalization),
                           normalized_tensor(post, post_mask, normalization),
                           torch.from_numpy(valid)[None,None])
        prediction.append(pred)
        preoperative.append(pre)
        postoperative.append(post)
        masks.append(valid)
    standard = accumulator.compute()
    expected = read(archive/'metrics.json')
    if expected != read(archive.parent/'best.json') or saved['valid_pixels'] != accumulator.pixels:
        raise ValueError('Archived prediction summaries disagree on metrics or support')
    for key_name in IMAGE_KEYS:
        if not np.isclose(standard[key_name], expected[key_name], rtol=3e-6, atol=1e-7):
            raise ValueError(f'Recalculated {key_name} does not match the archived {partition} metric')
    model_evidence = dict(archive_partition=saved['partition'], cases=saved['samples'], valid_pixels=accumulator.pixels,
                          archive_prediction_sha256=stamps.hexdigest(),
                          image_metrics={key_name:standard[key_name] for key_name in IMAGE_KEYS})
    return (np.stack(prediction).astype(np.float64), np.stack(preoperative).astype(np.float64),
            np.stack(postoperative).astype(np.float64), np.stack(masks), model_evidence)


def fold_data(models, fold, partition):
    measurements = {name:load_fold(run,fold,args,partition) for name,(run,args) in models.items()}
    _, pre, post, valid, _ = next(iter(measurements.values()))
    for entry in measurements.values():
        for values, reference in zip(entry[1:4], (pre,post,valid), strict=True):
            if not np.array_equal(values, reference, equal_nan=True):
                raise ValueError('Models use different ground truth or support')
    return {name:entry[0] for name,entry in measurements.items()}, pre, post, valid, {
        name:entry[-1] for name,entry in measurements.items()}


def fold_pairs(fold, label_key, group, table, arrays):
    prediction, pre, post, valid, evidence = arrays
    methods = (*prediction, *CONTROLS)
    labels = sorted(fold[label_key])
    patient = [group[label] for label in labels]
    eyes = table.loc[labels,'pre_PATIENT_Eye'].str.strip().str.upper().to_numpy()
    if not np.isin(eyes, ['OD','OS']).all():
        raise ValueError('Unrecognized eye laterality')
    statistics, members, counts = [], [], []
    removed_energy, before_energy, remaining_energy, fixed_unadjusted = [], [], [], []
    degenerate, excluded = 0, 0
    for i,j in combinations(range(len(labels)),2):
        if patient[i] == patient[j] or eyes[i] != eyes[j]:
            continue
        mask = valid[i] & valid[j]
        n = int(mask.sum())
        if not n:
            excluded += 1
            continue
        z = pre[i,mask] - pre[j,mask]
        raw_target = post[i,mask] - post[j,mask] - z
        nuisance = nuisance_direction(z)
        degenerate += nuisance is None
        observed = orthogonal_shape(raw_target,nuisance)
        centered = raw_target - raw_target.mean()
        before, after = np.mean(np.square(centered)), np.mean(np.square(observed))
        before_energy.append(before)
        remaining_energy.append(after)
        if before > 0:
            removed_energy.append(max(0., 1. - after/before))
        fixed = orthogonal_shape(-z,nuisance)
        zero = orthogonal_shape(np.zeros_like(z),nuisance)
        fixed_unadjusted.append(float(np.mean((-z+z.mean())*centered)))
        residuals = [orthogonal_shape(values[i,mask]-values[j,mask]-z,nuisance) for values in prediction.values()]
        residuals.extend((fixed,zero,.5*observed,observed,1.5*observed))
        statistics.append([pair_values(residual,observed) for residual in residuals])
        members.append((patient[i],patient[j]))
        counts.append(n)
    if not members:
        raise ValueError('No eligible patient pairs')
    stats = np.asarray(statistics)
    accuracies = pair_accuracies(stats[:,:,0])
    for name in ('fixed_post','fixed_mean_change'):
        if not np.all(accuracies[:,methods.index(name)] == .5):
            raise ValueError('The shared preoperative signal was not annihilated')
    half, truth, onehalf = [accuracies[:,methods.index(name)] for name in CONTROLS[2:]]
    # Only numerically ambiguous pairs around the predeclared threshold can vary by scale.
    truth_margin = stats[:,methods.index('oracle'),0]
    stable = (truth_margin <= (TIE_ATOL/1.5)) | (truth_margin > (TIE_ATOL/.5))
    if not (np.array_equal(half[stable],truth[stable]) and np.array_equal(onehalf[stable],truth[stable])):
        raise ValueError('Oracle scaling unexpectedly changed directional assignment')
    diag = dict(pairs=len(members), excluded_empty_masks=excluded, constant_Z_pairs=int(degenerate),
                pair_pixels_min=min(counts), pair_pixels_median=float(np.median(counts)), pair_pixels_max=max(counts),
                fraction_observed_centered_energy_removed=float(1-np.mean(remaining_energy)/np.mean(before_energy)),
                median_pair_observed_centered_energy_removed=float(np.median(removed_energy)),
                fixed_post_before_adjustment_accuracy=float(pair_accuracies(np.asarray(fixed_unadjusted)).mean()),
                oracle_scale_threshold_ambiguous_pairs=int((~stable).sum()))
    return np.asarray(members), stats, diag, evidence


def summarize(pairs, folds, methods=METHODS):
    patient_ids = sorted({int(patient) for members,*_ in pairs for patient in members.ravel()})
    index = {item:i for i,item in enumerate(patient_ids)}
    draws = np.random.default_rng(BOOTSTRAP_SEED).multinomial(
        len(patient_ids), np.full(len(patient_ids),1/len(patient_ids)), BOOTSTRAP_DRAWS)
    metrics, samples = [], []
    for fold, (members, margins, support, evidence) in zip(folds,pairs,strict=True):
        ids = np.array([[index[i],index[j]] for i,j in members])
        weights = draws[:,ids[:,0]] * draws[:,ids[:,1]]
        total = weights.sum(axis=1)
        valid = total > 0
        wins = pair_accuracies(margins[:,:,0])
        bootstrap = np.full((BOOTSTRAP_DRAWS,len(methods),2),np.nan)
        bootstrap[valid,:,0] = (weights[valid] @ wins) / total[valid,None]
        bootstrap[valid,:,1] = (weights[valid] @ margins[:,:,0]) / total[valid,None]
        fold_scores = {}
        for j,name in enumerate(methods):
            fold_scores[name] = dict(accuracy=float(wins[:,j].mean()), ties=int(np.count_nonzero(wins[:,j]==.5)),
                                    mean_margin_D2=float(margins[:,j,0].mean()),
                                    pair_shape_RMSE_D=float(np.sqrt(margins[:,j,1].mean())))
        metrics.append(dict(fold=fold['fold'], support=support, methods=fold_scores, evidence=evidence))
        samples.append(bootstrap)
    bootstrap = np.mean(samples,axis=0)
    valid = np.isfinite(bootstrap).all(axis=(1,2))
    if not valid.any():
        raise ValueError('No complete cluster-bootstrap draw')
    aggregate = {}
    for j,name in enumerate(methods):
        source = [row['methods'][name] for row in metrics]
        aggregate[name] = {key:dict(mean=float(np.mean([record[key] for record in source])),
                                    sd=float(np.std([record[key] for record in source])))
                           for key in ('accuracy','mean_margin_D2','pair_shape_RMSE_D')}
        for i,key in enumerate(('accuracy','mean_margin_D2')):
            aggregate[name][key]['ci95'] = np.quantile(bootstrap[valid,j,i],[.025,.975]).tolist()
    return dict(folds=metrics, aggregates=aggregate, unique_patients=len(patient_ids),
                valid_bootstrap_draws=int(valid.sum()), bootstrap_draws=BOOTSTRAP_DRAWS, bootstrap_seed=BOOTSTRAP_SEED)


def evaluate(root, partition, split_file, data_root, run=None):
    if (root is None) == (run is None):
        raise ValueError('Pass either a single saved run or the frozen four-model directory')
    check_projection()
    models, reference_folds = {}, None
    runs = {'model':run} if run is not None else {name:path_for_model(root,name,partition) for name in MODELS}
    for name,run_path in runs.items():
        cfg,args,folds,hashes = load_inputs(split_file,data_root,run_path)
        if cfg['k_folds'] != 3 or cfg['image_size'] != 128:
            raise ValueError('Expected the native image grid and three frozen folds')
        if reference_folds is not None and folds != reference_folds:
            raise ValueError('Model split differs from reference')
        reference_folds = folds
        models[name] = run_path,args
    frame = pd.read_excel(data_root/'paired_dataset.xlsx')
    _, patients,_ = _labels_and_groups(frame)
    table = frame.set_index('label_index',verify_integrity=True)
    key = PARTITIONS[partition][0]
    evidence = [fold_pairs(fold,key,patients,table,fold_data(models,fold,partition)) for fold in reference_folds]
    return dict(audit='PASS', partition=partition, method_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                **hashes, **summarize(evidence,reference_folds,(*models,*CONTROLS)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--iterations-root', dest='root', type=Path, help='Root of the frozen four archived model runs')
    source.add_argument('--run', type=Path, help='Single saved train or test run. Results use the model key.')
    parser.add_argument('--partition', choices=PARTITIONS, required=True)
    parser.add_argument('--split-file', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        print(json.dumps(evaluate(**vars(args)),indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
