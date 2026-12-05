"""Measure two-patient assignment of saved predictions in a frozen partition."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from score_saved_validation import PARTITIONS, load_inputs, pairs_for_fold
from patient_cv import _labels_and_groups


def image_margins(predicted_difference, observed_difference):
    margin = np.mean(predicted_difference * observed_difference)
    centered = margin - predicted_difference.mean() * observed_difference.mean()
    return margin, centered


def axis_error(predicted, observed):
    return abs((predicted - observed + 90) % 180 - 90) if np.isfinite(predicted) else 90.


def fold_pairs(run, partition, fold, args, table, groups):
    split_key, directory = PARTITIONS[partition]
    labels = sorted(fold[split_key])
    archive = run / f'fold_{fold["fold"]:02}' / directory / 'best'
    rows = pd.read_csv(archive/'predictions.csv').set_index('label_index',verify_integrity=True).loc[labels]
    eyes = table.loc[labels, 'pre_PATIENT_Eye'].str.strip().str.upper().to_numpy()
    if not np.isin(eyes, ['OD','OS']).all():
        raise ValueError('Unrecognized eye laterality')
    patients = [groups[label] for label in labels]
    predicted, observed, pres, valid = [], [], [], []
    for pred, pre, post, pre_mask, post_mask in pairs_for_fold(archive, fold, args, partition):
        pre = pre.astype(np.float64)
        pres.append(pre)
        predicted.append(pred - pre)
        observed.append(post - pre)
        valid.append(pre_mask & post_mask)
    truth = rows[['true_SIA_D','true_delta_X','true_delta_Y','true_axis_deg']].to_numpy(dtype=float)
    estimates = rows[['pred_SIA_D','pred_delta_X','pred_delta_Y','pred_axis_deg']].to_numpy(dtype=float)
    if not np.isfinite(truth[:,:3]).all() or not np.isfinite(estimates[:,:3]).all():
        raise ValueError('Missing SIA magnitude or vector data')
    margins, members = [], []
    for i,j in combinations(range(len(labels)),2):
        if eyes[i] != eyes[j] or patients[i] == patients[j]:
            continue
        mask = valid[i] & valid[j]
        if not mask.any():
            continue
        measured = (observed[i] - observed[j])[mask]
        model = image_margins((predicted[i] - predicted[j])[mask], measured)
        shared = image_margins((pres[j] - pres[i])[mask], measured)
        oracle = image_margins(measured, measured)
        dp, dy = estimates[i,:3]-estimates[j,:3], truth[i,:3]-truth[j,:3]
        angle = np.nan
        if min(truth[i,0], truth[j,0]) >= .1:
            a,b = estimates[[i,j],3]
            x,y = truth[[i,j],3]
            if not np.isfinite([x,y]).all():
                raise ValueError('Stable ground-truth axes must be defined')
            angle = (axis_error(a,y)+axis_error(b,x)-axis_error(a,x)-axis_error(b,y))/2
        members.append((patients[i],patients[j]))
        margins.append((*model, *shared, 0., 0., *oracle, dp[0]*dy[0], dp[1:]@dy[1:], angle))
    if not members:
        raise ValueError('No eligible patient pairs')
    return np.array(members), np.array(margins)


METRICS = ('image','shape','fixed_post_image','fixed_post_shape','mean_change_image','mean_change_shape',
           'oracle_image','oracle_shape','SIA_magnitude','SIA_vector','SIA_stable_axis')


def score(run, partition, split_file, data_root):
    config, args, folds, hashes = load_inputs(split_file, data_root, run)
    if config['k_folds'] != 3:
        raise ValueError('Expected the first three frozen patient folds')
    frame = pd.read_excel(data_root/'paired_dataset.xlsx')
    _, groups, _ = _labels_and_groups(frame)
    table = frame.set_index('label_index',verify_integrity=True)
    pairs = [fold_pairs(run, partition, fold, args, table, groups) for fold in folds]
    patients = sorted(set(np.concatenate([members.ravel() for members,_ in pairs])))
    patient_idx = {patient:i for i,patient in enumerate(patients)}
    draws = np.random.default_rng(66069).multinomial(len(patients), np.full(len(patients),1/len(patients)), 2000)
    folds_out, samples = [], []
    for fold, (members, margins) in zip(folds,pairs,strict=True):
        idx = np.array([[patient_idx[i],patient_idx[j]] for i,j in members])
        weights = draws[:,idx[:,0]] * draws[:,idx[:,1]]
        records, bootstrap = {}, {}
        for k,name in enumerate(METRICS):
            keep = np.isfinite(margins[:,k])
            values = margins[keep,k]
            wins = np.where(np.abs(values) <= 1e-12,.5,values > 0)
            if not len(wins):
                raise ValueError(f'No eligible pairs for {name}')
            w = weights[:,keep]
            denominators = w.sum(axis=1)
            bootstrap[name] = np.divide(w @ wins, denominators,
                out=np.full(len(denominators),np.nan),where=denominators>0)
            records[name] = dict(pairs=len(values),accuracy=float(wins.mean()),
                                 ties=int(np.count_nonzero(wins==.5)),mean_margin=float(values.mean()))
        folds_out.append(dict(fold=fold['fold'],metrics=records))
        samples.append(bootstrap)
    aggregate = {}
    for name in METRICS:
        values = [row['metrics'][name] for row in folds_out]
        replicates = np.mean([sample[name] for sample in samples],axis=0)
        aggregate[name] = dict(accuracy=float(np.mean([v['accuracy'] for v in values])),
                               mean_margin=float(np.mean([v['mean_margin'] for v in values])),
                               accuracy_ci95=np.nanquantile(replicates,[.025,.975]).tolist())
    return dict(partition=partition,unique_patients=len(patients),folds=folds_out,aggregates=aggregate,
                bootstrap_replicates=2000,bootstrap_seed=66069,**hashes)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True,type=Path)
    p.add_argument('--partition',required=True,choices=PARTITIONS)
    p.add_argument('--split-file',required=True,type=Path)
    p.add_argument('--data-root',required=True,type=Path)
    args = p.parse_args()
    print(json.dumps(score(**vars(args)),indent=2,allow_nan=False))
