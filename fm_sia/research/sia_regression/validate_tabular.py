"""Compare fixed SIA-only tabular regressors on three frozen validation folds."""
import argparse
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rtdl_num_embeddings import PiecewiseLinearEmbeddings, compute_bins
from scipy.stats import rankdata
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from tabm import TabM
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from fm_sia.research.individual_controls.validate_residual import aggregate, read_json, read_sia, sha256

from dataloader import numeric_features
from metrics import axis_metrics
from patient_cv import _labels_and_groups, _validate_splits


STABLE = 0.1
RANK_METRICS = ('SIA_MAE', 'SIA_RMSE', 'Vector_MAE', 'Vector_RMSE', 'DeltaX_MAE', 'DeltaY_MAE',
                'Axis_nonzero_MAE_deg', 'Axis_nonzero_RMSE_deg',
                'Axis_ge_0p1D_MAE_deg', 'Axis_ge_0p1D_RMSE_deg')
RIDGE = {'ridge_alpha': 47, 'rbf_alpha': 1, 'rbf_gamma': 0.25}
XGB = dict(n_estimators=200, max_depth=2, learning_rate=0.03, min_child_weight=8,
           subsample=0.8, colsample_bytree=1, reg_lambda=2, n_jobs=1, tree_method='hist',
           objective='reg:squarederror', device='cpu')
TABM = dict(epochs=100, batch_size=64, quantile_bins=8, embedding_width=8, n_blocks=2,
            d_block=64, k=8, dropout=0.1, lr=0.001, weight_decay=0.001)
TABPFN = dict(n_estimators=4, device='cpu', n_preprocessing_jobs=1)


def polar_targets(vector):
    magnitude = np.linalg.norm(vector, axis=1)
    stable = magnitude >= STABLE
    direction = np.zeros_like(vector)
    direction[stable] = vector[stable] / magnitude[stable, None]
    return magnitude, direction, stable


def to_vector(magnitude, direction):
    norm = np.linalg.norm(direction, axis=1, keepdims=True)
    unit = np.divide(direction, norm, out=np.zeros_like(direction), where=norm > 1e-8)
    return np.maximum(0, magnitude[:, None]) * unit


def regress(factory, train_x, val_x, magnitude, direction, stable):
    radius = factory().fit(train_x, magnitude).predict(val_x)
    xy = np.column_stack([factory().fit(train_x[stable], target).predict(val_x)
                          for target in direction[stable].T])
    return to_vector(radius, xy)


def predict_tabm(train_x, val_x, magnitude, direction, stable, seed):
    torch.manual_seed(seed)
    x = torch.from_numpy(train_x.astype(np.float32))
    y = torch.from_numpy(np.column_stack((magnitude, direction)).astype(np.float32))
    weight = torch.from_numpy(stable.astype(np.float32))
    val = torch.from_numpy(val_x.astype(np.float32))
    embeddings = PiecewiseLinearEmbeddings(compute_bins(x, TABM['quantile_bins']),
                                          TABM['embedding_width'], activation=False, version='B')
    model = TabM.make(n_num_features=x.shape[1], d_out=3, num_embeddings=embeddings,
                      n_blocks=TABM['n_blocks'], d_block=TABM['d_block'],
                      k=TABM['k'], dropout=TABM['dropout'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=TABM['lr'], weight_decay=TABM['weight_decay'])
    for _ in range(TABM['epochs']):
        for index in torch.randperm(len(x)).split(TABM['batch_size']):
            error = (model(x[index]) - y[index, None]).square()
            radial_loss = error[..., 0].mean()
            emphasis = weight[index, None]
            direction_loss = (error[..., 1:].mean(2) * emphasis).sum() / (
                emphasis.sum().clamp(min=1) * model.k)
            loss = radial_loss + direction_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        raw = model(val).mean(1).numpy().astype(np.float64)
    return to_vector(raw[:, 0], raw[:, 1:])


def score(pred, true):
    if pred.shape != true.shape or not np.isfinite(pred).all():
        raise ValueError('Expected finite matching SIA vectors')
    pred, true = np.asarray(pred, np.float64), np.asarray(true, np.float64)
    magnitude_error = np.linalg.norm(pred, axis=1) - np.linalg.norm(true, axis=1)
    vector_error = pred - true
    return dict(SIA_MAE=float(np.abs(magnitude_error).mean()),
                SIA_RMSE=float(np.sqrt(np.square(magnitude_error).mean())),
                SIA_Bias=float(magnitude_error.mean()),
                Vector_MAE=float(np.linalg.norm(vector_error, axis=1).mean()),
                Vector_RMSE=float(np.sqrt(np.square(vector_error).sum(1).mean())),
                DeltaX_MAE=float(np.abs(vector_error[:, 0]).mean()),
                DeltaY_MAE=float(np.abs(vector_error[:, 1]).mean()),
                **axis_metrics(pred, true))


def rank_metrics(models):
    output = {name: {} for name in models}
    for metric in RANK_METRICS:
        names = [name for name, values in models.items() if values.get(metric) is not None]
        ranks = rankdata([models[name][metric] for name in names], method='min')
        for name, rank in zip(names, ranks):
            output[name][metric] = int(rank)
    return output


def predict_fold(features, fold, columns, book, rows_by_label, seed, tabpfn_weights):
    train_labels, val_labels = fold['train'], fold['val']
    scale = StandardScaler().fit(features.loc[train_labels])
    train_x = scale.transform(features.loc[train_labels])
    val_x = scale.transform(features.loc[val_labels])
    train_q = read_sia(book, rows_by_label, train_labels, columns)
    magnitude, direction, stable = polar_targets(train_q)
    constant = to_vector(np.repeat(np.median(magnitude), len(val_x)),
                         np.broadcast_to(direction[stable].mean(0), (len(val_x), 2)))
    methods = {
        'Ridge': lambda: Ridge(alpha=RIDGE['ridge_alpha']),
        'RBF kernel ridge': lambda: KernelRidge(alpha=RIDGE['rbf_alpha'], kernel='rbf',
                                                gamma=RIDGE['rbf_gamma']),
        'XGBoost': lambda: XGBRegressor(random_state=seed, **XGB),
    }
    if tabpfn_weights is not None:
        from tabpfn import TabPFNRegressor

        methods['TabPFN-2.5'] = lambda: TabPFNRegressor(model_path=tabpfn_weights, random_state=seed,
                                                       **TABPFN)
    predictions = {'Constant polar': constant,
                   'Constant mean vector': np.broadcast_to(train_q.mean(0), constant.shape)}
    for name, factory in methods.items():
        predictions[name] = regress(factory, train_x, val_x, magnitude, direction, stable)
    predictions['TabM'] = predict_tabm(train_x, val_x, magnitude, direction, stable, seed)
    true = read_sia(book, rows_by_label, val_labels, columns).astype(np.float32)
    return dict(fold=fold['fold'], training=len(train_labels), validation=len(val_labels),
                metrics={name: score(q, true) for name, q in predictions.items()})


def run(data, reference_run, analytic_reference, tabpfn_weights=None):
    config_path = reference_run / 'config.json'
    config = read_json(config_path)
    excel = data / 'paired_dataset.xlsx'
    split_file = data / 'patient_10fold_splits.json'
    provenance = dict(reference_config_sha256=sha256(config_path), workbook_sha256=sha256(excel),
                      split_sha256=sha256(split_file), source_sha256=sha256(Path(__file__)))
    if provenance['workbook_sha256'] != config['excel_sha256'] or (
            config['k_folds'], len(config['conditions'])) != (3, 4):
        raise ValueError('Expected the locked four-field 012 protocol')
    splits = read_json(split_file)
    archive = read_json(reference_run / 'cv_summary.json')
    analytic = read_json(analytic_reference)
    if archive['reporting_partition'] != 'val' or analytic['partition'] != 'val':
        raise ValueError('Comparison inputs must contain validation scores')
    if any(analytic['provenance'][key] != provenance[key] for key in provenance if key != 'source_sha256'):
        raise ValueError('Analytic comparator differs from locked protocol')
    identity = [f'{side}_PATIENT_{field}' for side in ('pre', 'post')
                for field in ('PatientID', 'LastName', 'FirstName', 'DateOfBirth')]
    folds = []
    with pd.ExcelFile(excel) as book:
        frame = pd.read_excel(book, usecols=['label_index', *identity, *config['conditions']])
        labels, patients, fingerprint = _labels_and_groups(frame)
        _validate_splits(splits, labels, patients, fingerprint, config['seed'], 10)
        rows_by_label = {label: position for position, label in enumerate(labels, start=1)}
        features = frame.set_index('label_index')[config['conditions']].apply(pd.to_numeric, errors='raise')
        numeric_features(features, config['conditions'])
        for split, img_archive, analytic_fold in zip(splits['folds'][:3], archive['fold_results'],
                                                     analytic['folds'], strict=True):
            result = predict_fold(features, split, config['sia_columns'], book, rows_by_label,
                                  config['seed'], tabpfn_weights)
            if img_archive['fold'] != result['fold'] or analytic_fold['fold'] != result['fold']:
                raise ValueError('Comparison folds are misaligned')
            checked = result['metrics']['Ridge']
            subset = [key for key in checked if key in img_archive['best']]
            result['metrics']['012'] = {key: img_archive['best'][key] for key in subset}
            result['metrics']['064 analytic'] = {key: analytic_fold['metrics']['mean_delta_064_analytic'][key]
                                                 for key in subset}
            for key in ('Axis_ge_0p1D_GT_count', 'Axis_nonzero_GT_count'):
                if not all(row[key] == checked[key] for row in result['metrics'].values()):
                    raise ValueError('Stable axis eligibility differs from comparators')
            result['rank'] = rank_metrics(result['metrics'])
            folds.append(result)
            print(f"Finished validation fold {result['fold']}", flush=True)
    summary = {name: aggregate([fold['metrics'][name] for fold in folds]) for name in folds[0]['metrics']}
    versions = {name: version(name) for name in ('tabm', 'rtdl-num-embeddings', 'torch', 'scikit-learn', 'xgboost')}
    parameters = {'ridge': RIDGE, 'xgboost': XGB, 'tabm': TABM, 'seed': config['seed']}
    if tabpfn_weights is not None:
        versions['tabpfn'] = version('tabpfn')
        parameters['tabpfn'] = TABPFN
        provenance['tabpfn_local_weights_sha256'] = sha256(tabpfn_weights)
    return dict(partition='val', checkpoints=0, provenance=provenance, features=config['conditions'],
                versions=versions, hyperparameters=parameters,
                stable_axis_D=STABLE, folds=folds, aggregate=summary,
                aggregate_rank=rank_metrics({name: {key: stats['mean'] for key, stats in row.items()}
                                             for name, row in summary.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('data-root', 'reference-run', 'analytic-reference', 'output'):
        parser.add_argument('--' + flag, type=Path, required=True)
    parser.add_argument('--tabpfn-weights', type=Path, help='Optional existing TabPFN-2.5 regressor checkpoint')
    args = parser.parse_args()
    if args.tabpfn_weights is not None:
        args.tabpfn_weights = args.tabpfn_weights.resolve(strict=True)
        if not args.tabpfn_weights.is_file() or args.tabpfn_weights.suffix != '.ckpt':
            parser.error('--tabpfn-weights must be an existing .ckpt file')
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TABPFN_DISABLE_TELEMETRY'] = '1'
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        results = run(args.data_root, args.reference_run, args.analytic_reference, args.tabpfn_weights)
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(results, out, indent=2, ensure_ascii=False, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
