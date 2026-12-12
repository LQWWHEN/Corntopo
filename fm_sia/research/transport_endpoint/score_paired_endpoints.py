"""Compare the three matched transport endpoints from original FRONT prediction archives."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ARMS = ('transport', 'linear', 'additive')
ENDPOINTS = ('residual_skill', 'highpass_rmse_D')
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 2026


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def endpoint_values(totals):
    """Columns are reference SSE, pixels, three image SSEs and three high-pass SSEs."""
    ref, pixels = totals[..., :1], totals[..., 1:2]
    ordinary, high = totals[..., 2:5], totals[..., 5:8]
    skill = 1 - np.divide(ordinary, ref, out=np.full(ordinary.shape, np.nan), where=ref > 0)
    rmse = np.sqrt(np.divide(high, pixels, out=np.full(high.shape, np.nan), where=pixels > 0))
    return np.stack((skill, rmse), axis=-1)


def finite(value):
    return float(value) if np.isfinite(value) else None


def paired_summary(folds, arms=ARMS):
    """Use one sampled multiplicity per patient across all eyes and folds."""
    patients = sorted({p for group, _ in folds for p in group})
    lookup = {p: i for i, p in enumerate(patients)}
    draws = np.random.default_rng(BOOTSTRAP_SEED).multinomial(
        len(patients), np.full(len(patients), 1 / len(patients)), size=BOOTSTRAP_DRAWS)
    observed, resampled = [], []
    for groups, values in folds:
        pooled = np.zeros((len(patients), values.shape[1]))
        np.add.at(pooled, [lookup[group] for group in groups], values)
        observed.append(endpoint_values(pooled.sum(axis=0)))
        resampled.append(endpoint_values(draws @ pooled))
    observed = np.stack(observed)
    resampled = np.mean(resampled, axis=0)
    outcomes = {}
    support_key = f'supports_{arms[0]}'
    for side, arm in enumerate(arms[1:], 1):
        deltas = observed[:, 0] - observed[:, side]
        samples = resampled[:, 0] - resampled[:, side]
        effects = {}
        for ix, endpoint in enumerate(ENDPOINTS):
            differences = deltas[:, ix]
            draws_finite = samples[np.isfinite(samples[:, ix]), ix]
            interval = np.quantile(draws_finite, [.025, .975]).tolist() if len(draws_finite) else None
            wins = differences > 0 if endpoint == 'residual_skill' else differences < 0
            effects[endpoint] = dict(mean_difference=finite(differences.mean()), fold_differences=list(map(finite, differences)),
                                     favorable_folds=int(wins.sum()), ci95=interval, valid_draws=len(draws_finite))
        skill, high = (effects[metric] for metric in ENDPOINTS)
        checks = dict(positive_fold_mean_skill=(skill['mean_difference'] or 0) > 0,
                      skill_improves_at_least_two_folds=skill['favorable_folds'] >= 2,
                      skill_ci95_above_zero=skill['ci95'] is not None and skill['ci95'][0] > 0,
                      highpass_fold_mean_lower=(high['mean_difference'] or 0) < 0)
        outcomes[f'{arms[0]}_minus_{arm}'] = {'endpoints':effects, 'criteria':checks, support_key:all(checks.values())}
    coefficients = [{arm:dict(zip(ENDPOINTS,map(finite, values[i]),strict=True)) for i,arm in enumerate(arms)}
                    for values in observed]
    return dict(comparisons=outcomes, support=all(v[support_key] for v in outcomes.values()),
                unique_patients=len(patients), bootstrap_draws=BOOTSTRAP_DRAWS, bootstrap_seed=BOOTSTRAP_SEED), coefficients


def matching_recipe(configs):
    common = None
    for arm, cfg in configs.items():
        required = dict(transport_power_endpoint=arm, model='fm_sia', image_backbone='power_change_fno',
                        k_folds=3, epochs=200, image_size=128, eye_frame='native', augmentation='none',
                        best_metric='MAE', mean_change_reference=True, use_ema=False, save_checkpoints=True,
                        save_predictions=True, eval_samples=1, sample_steps=1, reconstruction_domain='valid',
                        image_loss_units='diopter', fno_layers=2, fno_hidden_channels=16, fno_modes=[12,12],
                        fno_domain_padding=0., lambda_sia=1.,
                        conditions=['pre_age_years','pre_GENERAL DATA_Cornea Front Astig',
                                    'pre_GENERAL DATA_K Max (Front)','pre_GENERAL DATA_Pachy Min'])
        if any(cfg.get(key) != value for key,value in required.items()):
            raise ValueError(f'{arm} is not the registered initial three-arm recipe')
        recipe = {k:v for k,v in cfg.items() if k not in ('save_dir','transport_power_endpoint')}
        if common is not None and recipe != common:
            different = sorted(key for key in recipe.keys() | common.keys() if recipe.get(key) != common.get(key))
            raise ValueError(f'Training recipes differ between arms: {different}')
        common = recipe


def selected_test(run, config, split_sha):
    """Bind the existing selected-only Test to its original training configuration."""
    training = run.parent / 'train'
    test_summary = run / 'cv_summary.json'
    source = training / 'config.json'
    receipt_path = run / 'selected_test_receipt.json'
    verification_path = run / 'saved_validation_verification.json'
    receipt, verification, summary = map(read, (receipt_path, verification_path, test_summary))
    identities = dict(train_config_sha256=digest(source), frozen_split_sha256=split_sha,
                      validation_verification_sha256=digest(verification_path), test_summary_sha256=digest(test_summary))
    expected = {**read(source),'validation_only':False,'save_predictions':True}
    if ((summary['test_mode'],summary['completed_folds'],summary['reporting_partition']) != ('selected_only',3,'test')
            or (receipt['status'],receipt['schema'],receipt['partition']) != ('PASS','selected_best_test_v1','test')
            or (verification['status'],verification['schema'],verification['partition']) != ('PASS','selected_best_validation_v1','val')
            or read(run / 'phase_timing.json')['training_seconds'] != 0
            or any(receipt.get(k) != v for k,v in identities.items())
            or any(verification.get(k) != identities[k] for k in ('train_config_sha256','frozen_split_sha256'))
            or {k:v for k,v in config.items() if k != 'save_dir'} != {k:v for k,v in expected.items() if k != 'save_dir'}
            or any([row['fold'] for row in rows] != [1,2,3] for rows in (receipt['checkpoints'],verification['checkpoints']))):
        raise ValueError('Test archive does not identify the original validation-selected run')
    return training, receipt, verification


def fold_reference(runs, count, partition, test_archives):
    reference, proof = None, {}
    for arm, run in runs.items():
        fold_dir = run / f'fold_{count:02d}'
        image = read(fold_dir / 'normalization.json')['image']
        selected_path = fold_dir / 'best_selection.json'
        selected = read(selected_path)
        if selected['metric'] != 'MAE' or not selected['persisted']:
            raise ValueError('Expected one persisted image-MAE-selected checkpoint per fold')
        if partition == 'test':
            training, receipt, verification = test_archives[arm]
            original_fold = training / fold_dir.name
            checked = verification['checkpoints'][count - 1]
            tested = receipt['checkpoints'][count - 1]
            best = fold_dir / 'test_results/best'
            files = dict(selection_sha256=digest(selected_path), test_metrics_sha256=digest(best.parent/'best.json'),
                         predictions_csv_sha256=digest(best/'predictions.csv'), evaluation_sha256=digest(best/'evaluation.json'))
            if (image != read(original_fold/'normalization.json')['image']
                    or selected != read(original_fold/'best_selection.json')
                    or (checked['epoch'],tested['epoch']) != (selected['epoch'],)*2
                    or tested['checkpoint_sha256'] != checked['checkpoint_sha256']
                    or checked['validation_metrics_sha256'] != digest(original_fold/'validation_results/best.json')
                    or any(tested.get(k) != v for k,v in files.items())):
                raise ValueError('Test selection, prediction records or mean-change provenance differ from the frozen archive')
        if reference is not None and image != reference:
            raise ValueError('Model arms do not have the same saved training-fold image normalization and mean change')
        reference = image
        proof[arm] = dict(selected_epoch=selected['epoch'], normalization_sha256=digest(fold_dir/'normalization.json'))
    scale, minimum = reference['scale'], reference['minimum']
    m = np.asarray(reference['mean_change'],dtype=np.float64)
    if m.shape != (128,128) or not np.isfinite(m).all() or not np.isfinite([minimum,scale]).all() or scale <= 0:
        raise ValueError('Expected a finite native mean-change map and positive training scale')
    return m * scale, dict(scale=scale,minimum=minimum,models=proof)


def evaluate(runs, partition, split_file, data_root, *, arms=ARMS, check_recipe=matching_recipe):
    detail = Path(__file__).resolve().parents[1] / 'detail_metrics'
    sys.path.insert(0,str(detail))
    import pandas as pd
    from pair_assignment_adjusted import fold_data
    from paired_metrics import paired_statistics
    from patient_cv import _labels_and_groups
    from score_saved_validation import load_inputs, PARTITIONS

    models, configs, reference_folds, hashes = {}, {}, None, None
    for name,run in runs.items():
        config, args, folds, input_hashes = load_inputs(split_file,data_root,run)
        if reference_folds is not None and (folds != reference_folds or hashes != input_hashes):
            raise ValueError('The three arms must use the same frozen patient folds and workbook')
        reference_folds, hashes = folds,input_hashes
        configs[name], models[name] = config,(run,args)
    if len(arms) != 3 or set(configs) != set(arms):
        raise ValueError('Expected three matched arms')
    check_recipe(configs)
    if [fold['fold'] for fold in reference_folds] != [1,2,3]:
        raise ValueError('The matched comparison requires the original first three folds')
    test = {arm:selected_test(run,configs[arm],hashes['split_sha256']) for arm,run in runs.items()} if partition == 'test' else {}
    if partition == 'validation' and any(not cfg['validation_only'] for cfg in configs.values()):
        raise ValueError('Validation comparison requires the original validation-only archives')
    _, patients, _ = _labels_and_groups(pd.read_excel(data_root/'paired_dataset.xlsx'))
    records, pooled = [], []
    for fold in reference_folds:
        count = fold['fold']
        mean_D, normalization = fold_reference(runs,count,partition,test)
        predictions,pre,truth,masks,evidence = fold_data(models,fold,partition)
        labels = sorted(fold[PARTITIONS[partition][0]])
        if len(labels) != len(masks):
            raise ValueError('Archive count differs from the frozen patient population')
        rows = []
        for i in range(len(labels)):
            per_arm = [paired_statistics(predictions[m][i],truth[i],pre[i],mean_D,masks[i]) for m in arms]
            rows.append([per_arm[0]['residual_target_ss'],per_arm[0]['pixels'],
                         *[m['error_ss'] for m in per_arm],*[m['highpass_error_ss'] for m in per_arm]])
        values = np.asarray(rows,dtype=np.float64)
        pooled.append(([patients[label] for label in labels],values))
        records.append(dict(fold=count,eyes=len(labels),valid_pixels=int(values[:,1].sum()),
                            reference_sse_D2=float(values[:,0].sum()),normalization=normalization,archive_evidence=evidence))
    comparison, scores = paired_summary(pooled, arms)
    for row,score in zip(records,scores,strict=True):
        row['arm_endpoints'] = score
    return dict(audit='PASS',partition=partition,highpass_sigma_px=2.0,method_sha256=digest(Path(__file__)),
                aggregation='pooled eye sums within fold, then equal fold weights',**hashes,folds=records,**comparison)


def main():
    import torch
    from threadpoolctl import threadpool_limits

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partition',choices=('validation','test'),required=True)
    for name in (*ARMS,'split-file','data-root','output'):
        p.add_argument('--'+name,type=Path,required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new private aggregate JSON path')
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        result = evaluate({arm:getattr(args,arm) for arm in ARMS},args.partition,args.split_file,args.data_root)
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
