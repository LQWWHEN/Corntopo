"""Score geodesic and flat graph-flow endpoints on frozen native predictions."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'cddpm'))
ARMS = ('geodesic', 'flat')
ENDPOINTS = ('geodesic_skill_vs_P_plus_M', 'boundary_rmse_D_geodesic_minus_flat')
N_DRAWS, SEED = 2000, 2026


def eye_terms(pre, observed, geodesic, flat, known, common, mean_change):
    """Keep all common pixels, including pixels outside any complete training window."""
    from model.graph_flow_geometry import RADIUS, WINDOWS, complete_window_ids, native_boundary_distance

    if np.any(common & ~known):
        raise ValueError('The common scoring domain extends beyond the preoperative mask')
    band = known & (native_boundary_distance(known) <= RADIUS + 1e-12)
    common_band = common & band
    complete = np.zeros(known.shape, dtype=bool)
    for index in complete_window_ids(known, common):
        complete[WINDOWS[index]] = True
    coverage = [[int(np.count_nonzero(domain & mask)) for mask in (known, common, complete & common)]
                for domain in (known, band)]
    reference_error = observed[common] - pre[common] - mean_change[common]
    geodesic_error = observed[common] - geodesic[common]
    band_errors = [observed[common_band] - model[common_band] for model in (geodesic, flat)]
    return [reference_error @ reference_error, geodesic_error @ geodesic_error,
            int(common_band.sum()), *[error @ error for error in band_errors]], coverage


def endpoint_values(totals):
    reference, actual, pixels, geodesic, flat = np.moveaxis(np.asarray(totals,dtype=np.float64), -1, 0)
    def divide(values, denominator):
        return np.divide(values, denominator, out=np.full_like(values, np.nan), where=denominator > 0)
    skill = 1. - divide(actual, reference)
    band = np.sqrt(divide(geodesic, pixels)) - np.sqrt(divide(flat, pixels))
    return np.stack((skill, band), axis=-1)


def finite(value):
    return float(value) if np.isfinite(value) else None


def paired_endpoints(folds, partition):
    """Draw patients once and reuse that multiplicity in every appearance and endpoint."""
    groups = sorted({p for subjects, _ in folds for p in subjects})
    mapping = {p: i for i,p in enumerate(groups)}
    n = len(groups)
    draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=N_DRAWS)
    point, boot = [], []
    for subjects, rows in folds:
        values = np.zeros((n, 5), dtype=np.float64)
        np.add.at(values, [mapping[s] for s in subjects], rows)
        point.append(endpoint_values(values.sum(axis=0)))
        boot.append(endpoint_values(draws @ values))
    point, sample = np.stack(point), np.mean(boot, axis=0)
    results, criteria = {}, {}
    for i, name in enumerate(ENDPOINTS):
        draws = sample[np.isfinite(sample[:,i]),i]
        interval = np.quantile(draws, [.025,.975]).tolist() if len(draws) else None
        direction = 1 if i == 0 else -1
        mean = finite(point[:,i].mean())
        wins = int((direction * point[:,i] > 0).sum())
        results[name] = dict(mean=mean, folds=list(map(finite,point[:,i])), favorable_folds=wins,
                             ci95=interval, valid_draws=len(draws))
        if partition == 'validation':
            criteria[name] = dict(favorable_mean=mean is not None and direction*mean > 0,
                                  favorable_two_folds=wins >= 2,
                                  favorable_ci95=interval is not None and all(direction*x > 0 for x in interval))
    summary = dict(endpoints=results, patient_clusters=n, bootstrap_draws=N_DRAWS, bootstrap_seed=SEED)
    if partition == 'validation':
        summary.update(validation_criteria=criteria, mechanism_supported=all(all(v.values()) for v in criteria.values()))
    return summary


def coverage_summary(per_eye):
    summary = {}
    for index, region in enumerate(('whole','boundary')):
        known, common, complete = np.asarray(per_eye)[:,index,:].T
        def fractions(numerator, denominator):
            keep = denominator > 0
            return np.quantile(numerator[keep] / denominator[keep], [0,.05,.5,.95,1]).tolist() if keep.any() else None
        summary[region] = dict(preoperative_pixels=int(known.sum()), common_pixels=int(common.sum()),
                               complete_window_common_pixels=int(complete.sum()), common_pixels_min=int(common.min()),
                               eyes_without_common_pixels=int((common == 0).sum()),
                               observed_eyes_without_complete_window_pixels=int(((complete == 0) & (common > 0)).sum()),
                               common_over_preoperative_eye_quantiles=fractions(common,known),
                               complete_over_common_eye_quantiles=fractions(complete,common))
    return summary


def check_recipes(configs):
    required = dict(image_backbone='graph_flow', model='fm_sia', input_maps=['FRONT'],output_maps=['FRONT'],
                    k_folds=3,epochs=200,image_size=128,eye_frame='native',augmentation='none',strict_determinism=True,
                    best_metric='MAE',mean_change_reference=True,use_ema=False,save_checkpoints=True,save_predictions=True,
                    eval_samples=4,sample_steps=16,ode_solver='euler',reconstruction_domain='valid', loss_balance='fixed',
                    image_loss_units='diopter',lr=1e-4,lambda_sia=1.,fusion_method='film',sia_mode='vector',sia_prediction='flow',
                    conditions=['pre_age_years','pre_GENERAL DATA_Cornea Front Astig',
                                'pre_GENERAL DATA_K Max (Front)','pre_GENERAL DATA_Pachy Min'])
    for name,config in configs.items():
        if config.get('graph_flow_endpoint') != name or any(config.get(k) != v for k,v in required.items()):
            raise ValueError(f'{name} is not the registered initial graph-flow recipe')
    shared = set(configs['geodesic']) | set(configs['flat'])
    for key in shared - {'graph_flow_endpoint','save_dir'}:
        if key not in configs['geodesic'] or key not in configs['flat'] or configs['geodesic'][key] != configs['flat'][key]:
            raise ValueError(f'Initial graph-flow recipes differ in {key}')


def evaluate(runs, partition, split_file, data_root):
    research = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(research/'detail_metrics'),str(research)]
    import pandas as pd
    from pair_assignment_adjusted import fold_data
    from patient_cv import _labels_and_groups
    from test_saved_run import compare_metrics
    from transport_endpoint.score_paired_endpoints import fold_reference, selected_test
    from score_saved_validation import PARTITIONS, digest, load_inputs, read_json

    def frozen_sources(run):
        code = run.parent/'code/fm_sia/cddpm'
        return {name:digest(code/name) for name in ('train.py','model/graph_flow_endpoint.py','model/graph_flow_geometry.py')}

    identities = {name:frozen_sources(run) for name,run in runs.items()}
    if identities['geodesic'] != identities['flat']:
        raise ValueError('Graph-flow arms do not share the frozen training and graph implementation')
    configs, models, reference, hashes = {}, {}, None, None
    for name,run in runs.items():
        config,args,folds,inputs = load_inputs(split_file,data_root,run)
        if reference is not None and (folds != reference or inputs != hashes):
            raise ValueError('Matched arms must use the same frozen patient split and workbook')
        configs[name],models[name],reference,hashes = config,(run,args),folds,inputs
    check_recipes(configs)
    if [fold['fold'] for fold in reference] != [1,2,3]:
        raise ValueError('Exactly the first three frozen folds are required')
    if partition == 'validation' and any(not config['validation_only'] for config in configs.values()):
        raise ValueError('Validation requires the original validation-only run directories')
    if partition == 'validation':
        for run in runs.values():
            summary = read_json(run/'cv_summary.json')
            if summary['reporting_partition'] != 'val' or [row['fold'] for row in summary['fold_results']] != [1,2,3]:
                raise ValueError('Original run summary does not describe all three Validation folds')
    test_archives = {name:selected_test(run,configs[name],hashes['split_sha256']) for name,run in runs.items()} if partition == 'test' else {}
    _, patient_by_label, _ = _labels_and_groups(pd.read_excel(data_root/'paired_dataset.xlsx'))
    split_key, folder = PARTITIONS[partition]
    records, grouped = [], []
    for fold in reference:
        number = fold['fold']
        mean_change, proof = fold_reference(runs,number,partition,test_archives)
        for name,run in runs.items():
            fold_dir = run/f'fold_{number:02d}'
            report = read_json(fold_dir/folder/'best/evaluation.json')
            if (report['graph_flow_endpoint'],report['eval_samples'],report['point_ode_steps']) != (name,4,16):
                raise ValueError('Raw predictions do not identify the requested graph and fixed image trajectories')
            if partition == 'validation':
                history = read_json(fold_dir/'history.json')
                if [row['epoch'] for row in history] != list(range(1,201)):
                    raise ValueError('Validation fold does not contain its complete 200-epoch history')
                best = min((row for row in history if 'validation' in row),key=lambda row:row['validation']['MAE'])
                if best['epoch'] != proof['models'][name]['selected_epoch']:
                    raise ValueError('Validation archive does not reproduce its original MAE-selected epoch')
                compare_metrics(best['validation'],read_json(fold_dir/folder/'best.json'))
        predictions,pre,truth,common,evidence = fold_data(models,fold,partition)
        known = np.isfinite(pre)
        if configs['geodesic']['invalid_zero']:
            known &= pre != 0
        labels = sorted(fold[split_key])
        eyes = zip(pre,truth,predictions['geodesic'],predictions['flat'],known,common,strict=True)
        rows = [eye_terms(*eye,mean_change) for eye in eyes]
        values, coverage = zip(*rows,strict=True)
        totals = np.asarray(values,dtype=np.float64)
        grouped.append(([patient_by_label[label] for label in labels],totals))
        summary = coverage_summary(coverage)
        if summary['whole']['common_pixels'] != evidence['geodesic']['valid_pixels']:
            raise ValueError('Paired endpoints do not cover the entire official image domain')
        records.append(dict(fold=number,eyes=len(labels),archive_evidence=evidence,normalization=proof,coverage=summary,
                            summed_reference_sse_D2=float(totals[:,0].sum()),
                            summed_geodesic_sse_D2=float(totals[:,1].sum()),
                            boundary_geodesic_sse_D2=float(totals[:,3].sum()),boundary_flat_sse_D2=float(totals[:,4].sum())))
    return dict(audit='PASS',partition=partition,folds=records,**hashes,shared_source_sha256=identities['geodesic'],
                method_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                coverage_quantiles=[0,.05,.5,.95,1],**paired_endpoints(grouped,partition))


def main():
    import torch
    from threadpoolctl import threadpool_limits

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partition',choices=('validation','test'),required=True)
    for field in (*ARMS,'split-file','data-root','output'):
        p.add_argument('--'+field,type=Path,required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Choose a new private aggregate JSON path')
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        result = evaluate({arm:getattr(a,arm) for arm in ARMS},a.partition,a.split_file,a.data_root)
    with a.output.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
