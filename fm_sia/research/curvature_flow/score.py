"""Matched, frozen power-flow arms on registered native pixel and derivative scales."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/'transport_endpoint'), str(HERE.parent/'detail_metrics')]
from score_paired_endpoints import digest, evaluate as evaluate_images, read
from power_second_difference import score_eye, readouts


ARMS = ('local', 'pooled', 'source')
STEPS = (1, 2)
SEED = 84
DRAWS = 2000


def matching_recipe(configs):
    common = None
    for arm, cfg in configs.items():
        required = dict(curvature_flow=arm, model='fm_sia', image_backbone='power_change_fno',
                        k_folds=3, epochs=200, image_size=128, eye_frame='native', augmentation='none',
                        best_metric='MAE', mean_change_reference=True, use_ema=False, save_checkpoints=True,
                        save_predictions=True, eval_samples=1, sample_steps=100, ode_solver='euler',
                        reconstruction_domain='valid', image_loss_units='diopter', fno_layers=4,
                        fno_hidden_channels=32, fno_modes=[24,24], fno_domain_padding=.05, lambda_sia=1.,
                        lambda_axis=1., axis_loss_min_magnitude=.1, lr=.0001, seed=42, eval_seed=2026,
                        batch_size=8, sia_prediction='polar_direct', fusion_method='film', strict_determinism=True,
                        conditions=['pre_age_years','pre_GENERAL DATA_Cornea Front Astig',
                                    'pre_GENERAL DATA_K Max (Front)','pre_GENERAL DATA_Pachy Min'])
        if any(cfg.get(k) != v for k, v in required.items()):
            raise ValueError(f'{arm} differs from the registered initial configuration')
        recipe = {k:v for k,v in cfg.items() if k not in ('save_dir','curvature_flow')}
        if common is not None and common != recipe:
            raise ValueError('Unequal initial recipes beyond the rate intervention')
        common = recipe


def summarize_detail(records):
    """Eye means within patient, patient means within fold, then mean of fold skills."""
    patients = sorted({pid for ids, _, _ in records for pid in ids})
    ix = {pid:i for i,pid in enumerate(patients)}
    draws = np.random.default_rng(SEED).multinomial(len(ix), np.full(len(ix), 1/len(ix)), DRAWS)
    weights = np.concatenate([np.ones((1, len(ix))), draws])
    fold_metrics, coverage = [], []
    for ids, energies, counts in records:
        per_step, numbers = [], []
        for scale in range(len(STEPS)):
            ok = counts[:,scale] > 0
            n = np.zeros(len(ix))
            total = np.zeros((len(ix), len(ARMS), 4))
            index = [ix[pid] for pid, eligible in zip(ids,ok,strict=True) if eligible]
            if not index:
                raise ValueError('A fold has no supported centers')
            np.add.at(n,index,1)
            np.add.at(total,index,energies[ok,scale])
            means = total / np.maximum(1,n[:,None,None])
            draws_n = weights @ (n > 0)
            pooled = np.einsum('bp,pac->bac',weights,means)
            pooled = np.divide(pooled,draws_n[:,None,None],out=np.full_like(pooled,np.nan),
                               where=draws_n[:,None,None] > 0)
            per_step.append(readouts(pooled))
            numbers.append(dict(eligible_eyes=int(ok.sum()),excluded_eyes=int((~ok).sum()),
                                patients=int((n>0).sum()),centers=int(counts[:,scale].sum())))
        fold_metrics.append(per_step)
        coverage.append(numbers)

    def estimate(metric):
        point = metric[:,0]
        samples = metric[:,1:].mean(0)
        usable = samples[np.isfinite(samples)]
        if not np.isfinite(point).all() or not len(usable):
            raise ValueError('No defined fold estimate or usable patient resample')
        return dict(mean=float(point.mean()),folds=point.tolist(),valid_draws=len(usable),
                    ci95=np.quantile(usable,[.025,.975]).tolist(),positive_folds=int((point>0).sum()))

    results = {}
    supported = True
    for j, step in enumerate(STEPS):
        skill = np.stack([row[j]['skill'] for row in fold_metrics])
        rmse = np.stack([row[j]['rmse'] for row in fold_metrics])
        baseline = np.sqrt(np.stack([row[j]['reference_mse'] for row in fold_metrics]))
        arm_scores = {arm:dict(skill=estimate(skill[:,:,i]),rmse=estimate(rmse[:,:,i]))
                      for i,arm in enumerate(ARMS)}
        contrasts = {arm:estimate(skill[:,:,0]-skill[:,:,i]) for i,arm in enumerate(ARMS) if i}
        gains = [arm_scores['local']['skill'],*contrasts.values()]
        passed = all(v['ci95'][0] > 0 and v['positive_folds'] >= 2 for v in gains)
        supported &= passed
        results[str(step)] = dict(spacing_mm=step*.1, reference_rmse=estimate(baseline[:,:,0]),
                                  by_arm=arm_scores,local_minus=contrasts,support=passed,
                                  coverage=[row[j] for row in coverage])
    return dict(patient_clusters=len(ix),bootstrap_seed=SEED,bootstrap_draws=DRAWS,
                scales=results,detail_support=supported)


def evaluate(runs, partition, split_file, data_root):
    # Reuse the archived transport audit including the selected Test identity and the P+M binding.
    result = evaluate_images(runs, partition, split_file, data_root, arms=ARMS, check_recipe=matching_recipe)
    import pandas as pd
    from pair_assignment_adjusted import fold_data
    from patient_cv import _labels_and_groups
    from score_saved_validation import load_inputs, PARTITIONS

    _, patients, _ = _labels_and_groups(pd.read_excel(data_root/'paired_dataset.xlsx'))
    _, args, folds, _ = load_inputs(split_file, data_root, runs['local'])
    models = {name:(runs[name],args) for name in ARMS}
    records = []
    for fold in folds:
        folder = f"fold_{fold['fold']:02d}"
        stats = read(runs['local']/folder/'normalization.json')['image']
        change = np.asarray(stats['mean_change'],dtype=np.float64)*stats['scale']
        for arm in ARMS:
            evaluation = read(runs[arm]/folder/PARTITIONS[partition][1]/'best'/'evaluation.json')
            if (evaluation['curvature_flow'],evaluation['point_ode_steps']) != (arm, 0 if arm == 'source' else 100):
                raise ValueError('The actual integration protocol differs from the frozen model')
        prediction, pre, post, masks, _ = fold_data(models,fold,partition)
        ids = [patients[label] for label in sorted(fold[PARTITIONS[partition][0]])]
        energies, counts = [], []
        for i,mask in enumerate(masks):
            base = pre[i].astype(np.float64) + change
            delta = np.stack([prediction[arm][i] - base for arm in ARMS])
            rows = [score_eye(delta,post[i]-base,mask,step) for step in STEPS]
            energies.append([energy[0] for energy,_ in rows])
            counts.append([n[0] for _,n in rows])
        records.append((ids,np.asarray(energies),np.asarray(counts)))
    result['detail'] = summarize_detail(records)
    result['whole_image_comparison'] = result.pop('support')
    result['support'] = result['detail']['detail_support'] and np.mean(
        [fold['arm_endpoints']['local']['residual_skill'] for fold in result['folds']]).item() > 0
    result['design_sha256'] = digest(Path(__file__))
    result['derivative_sha256'] = digest(HERE.parent/'detail_metrics/power_second_difference.py')
    return result


def main():
    from threadpoolctl import threadpool_limits
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partition',required=True,choices=('validation','test'))
    for name in (*ARMS,'split-file','data-root','output'):
        p.add_argument('--'+name,type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        report = evaluate({arm:getattr(args,arm) for arm in ARMS},args.partition,args.split_file,args.data_root)
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
