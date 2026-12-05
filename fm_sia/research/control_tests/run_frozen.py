"""Reproduce frozen controls on validation, then score the untouched test folds."""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def scoring_tolerance(key, bounds):
    if key.startswith('Axis_') and key.endswith('_deg'):
        return bounds['sia_axis_degrees']
    if key.endswith(('_count', '_coverage')):
        return 0
    if key.startswith(('SIA_', 'Vector_', 'DeltaX_', 'DeltaY_')):
        return bounds['sia_diopters']
    return bounds['image']


def score_gate(actual, archived, bounds, trail=()):
    differences = {}
    for key, expected in archived.items():
        value = actual.get(key)
        path = (*trail, key)
        if isinstance(expected, dict):
            differences.update(score_gate(value or {}, expected, bounds, path))
        elif expected is None or value is None:
            if value != expected:
                differences['/'.join(path)] = {'actual': value, 'expected': expected}
        elif not np.isclose(float(value), float(expected), rtol=0, atol=scoring_tolerance(key, bounds)):
            differences['/'.join(path)] = {'actual': value, 'expected': expected}
    return differences


def fit_atlas(atlas, args, fold, frame, patients, stats):
    columns = [f'pre_CORNEA EDGE_{field}' for field in atlas.CENTER_COLUMNS]
    centers = {label: value for label, value in zip(frame.index, frame[columns].to_numpy(np.float64))
               if np.isfinite(value).all()}
    train = [label for label in fold['train'] if label in centers]
    donors = atlas.permutations(train, frame, patients, 42 + fold['fold'])
    means, support = atlas.atlas_fit(train, centers, donors, args.data_root)

    def evaluate(partition):
        labels = fold[partition]
        eligible = [label for label in labels if label in centers]
        offset = 100 if partition == 'val' else 200
        donors = atlas.permutations(eligible, frame, patients, 42 + fold['fold'] + offset)
        return atlas.validate(labels, centers, donors, args.data_root, means, stats['FRONT'])

    return evaluate


def fit_translation(translation, args, fold, frame, stats):
    positions = {}
    for label, row in frame.iterrows():
        positions[label] = tuple(np.array([row[f'{phase}_CORNEA EDGE_{key}']
                                           for key in translation.CENTER_COLUMNS], dtype=float)
                                 for phase in ('pre', 'post'))
    changes, support, _ = translation.fit_changes(fold['train'], positions, args.data_root, stats)
    return lambda partition: translation.evaluate_validation(fold[partition], args.data_root, changes,
                                                              support, stats['FRONT'])


def fit_individual(individual, args, fold, frame, patients, stats):
    train = fold['train']
    train_pre = individual.read_maps(args, train, 'pre', stats)
    train_post, train_valid = individual.read_maps(args, train, 'post', stats)
    train_valid &= train_pre[1]
    delta = individual.mean_delta(train_pre[0], train_post, train_valid)
    residuals = np.where(train_valid, train_post - train_pre[0] - delta, 0)
    x = individual.numeric_features(frame.loc[train], args.conditions)
    y = individual.numeric_features(frame.loc[train], args.sia_columns)
    analytic = individual.fit_reference(x[:, -3:-1], y, x[:, -1])

    def evaluate(partition):
        labels = fold[partition]
        val_pre = individual.read_maps(args, labels, 'pre', stats)
        val_features = individual.numeric_features(frame.loc[labels], args.conditions)
        train_x, val_x = individual.feature_matrices(train_pre, val_pre, x, val_features)
        residual = individual.ridge(train_x, residuals.reshape(len(train), -1), val_x)
        residual = residual.reshape(val_pre[0].shape)
        q_polar, q_ind = individual.predict_polar(train_x, y, val_x)
        mean = np.broadcast_to(y.mean(0), q_ind.shape)
        eye = (val_features[:, -1] > 0).astype(int)
        q_064 = np.array(analytic['target'])[eye] + analytic['slope'] * (
            val_features[:, -3:-1] - np.array(analytic['pre'])[eye])
        perm = individual.permuted_patients(val_features[:, -1], np.array([patients[k] for k in labels]))
        pre, valid_pre = val_pre
        anchor = np.where(valid_pre, pre + delta, 0)
        estimates = {'persistence': (pre, None), 'mean_delta_mean_vector': (anchor, mean),
                     'mean_delta_polar_constant': (anchor, q_polar), 'mean_delta_064_analytic': (anchor, q_064),
                     'individual_residual': (np.where(valid_pre, anchor + residual, 0), q_ind),
                     'mismatched_residual': (np.where(valid_pre, anchor + residual[perm], 0), q_ind[perm])}
        post, valid_post = individual.read_maps(args, labels, 'post', stats)
        q_true = individual.numeric_features(frame.loc[labels], args.sia_columns).astype(np.float32)
        valid = valid_pre & valid_post
        return dict(samples=len(labels), pixels=int(valid.sum()), metrics={
            name: individual.score(image, vector, post, q_true, valid, stats['scale'])
            for name, (image, vector) in estimates.items()})

    return evaluate


def train_tabm(table, train_x, magnitude, direction, stable, seed):
    recipe = table.TABM
    torch.manual_seed(seed)
    x = torch.from_numpy(train_x.astype(np.float32))
    y = torch.from_numpy(np.column_stack((magnitude, direction)).astype(np.float32))
    weight = torch.from_numpy(stable.astype(np.float32))
    embeddings = table.PiecewiseLinearEmbeddings(table.compute_bins(x, recipe['quantile_bins']),
                                                 recipe['embedding_width'], activation=False, version='B')
    model = table.TabM.make(n_num_features=x.shape[1], d_out=3, num_embeddings=embeddings,
                            n_blocks=recipe['n_blocks'], d_block=recipe['d_block'], k=recipe['k'],
                            dropout=recipe['dropout'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe['lr'], weight_decay=recipe['weight_decay'])
    for _ in range(recipe['epochs']):
        for index in torch.randperm(len(x)).split(recipe['batch_size']):
            error = (model(x[index]) - y[index, None]).square()
            emphasis = weight[index, None]
            angular = (error[..., 1:].mean(2) * emphasis).sum() / (emphasis.sum().clamp(min=1) * model.k)
            optimizer.zero_grad()
            (error[..., 0].mean() + angular).backward()
            optimizer.step()
    model.eval()
    return model


def tabular_predictor(table, factory, train_x, magnitude, direction, stable):
    radial = factory().fit(train_x, magnitude)
    angular = [factory().fit(train_x[stable], component) for component in direction[stable].T]

    def predict(features):
        return table.to_vector(radial.predict(features),
                               np.column_stack([reg.predict(features) for reg in angular]))

    return predict


def fit_tabular(table, args, fold, frame):
    train = fold['train']
    transform = table.StandardScaler().fit(frame.loc[train, args.conditions])
    train_x = transform.transform(frame.loc[train, args.conditions])
    train_q = table.numeric_features(frame.loc[train], args.sia_columns)
    magnitude, direction, stable = table.polar_targets(train_q)
    factories = {'Ridge': lambda: table.Ridge(alpha=table.RIDGE['ridge_alpha']),
                 'RBF kernel ridge': lambda: table.KernelRidge(alpha=table.RIDGE['rbf_alpha'], kernel='rbf',
                                                               gamma=table.RIDGE['rbf_gamma']),
                 'XGBoost': lambda: table.XGBRegressor(random_state=42, **table.XGB)}
    if args.tabpfn_weights is not None:
        from tabpfn import TabPFNRegressor
        factories['TabPFN-2.5'] = lambda: TabPFNRegressor(model_path=args.tabpfn_weights, random_state=42,
                                                        **table.TABPFN)
    predictors = {name: tabular_predictor(table, factory, train_x, magnitude, direction, stable)
                  for name, factory in factories.items()
                  if args.tabular_models is None or name in args.tabular_models}
    if args.tabular_models is None or 'TabM' in args.tabular_models:
        model = train_tabm(table, train_x, magnitude, direction, stable, 42)

        @torch.no_grad()
        def predict_tabm(features):
            raw = model(torch.from_numpy(features.astype(np.float32))).mean(1).numpy().astype(np.float64)
            return table.to_vector(raw[:, 0], raw[:, 1:])

        predictors['TabM'] = predict_tabm
    if args.tabular_models is None:
        predictors['Constant mean vector'] = lambda features: np.broadcast_to(train_q.mean(0), (len(features), 2))
        predictors['Constant polar'] = lambda features: table.to_vector(
            np.repeat(np.median(magnitude), len(features)),
            np.broadcast_to(direction[stable].mean(0), (len(features), 2)))

    def evaluate(partition, enabled=None):
        labels = fold[partition]
        features = transform.transform(frame.loc[labels, args.conditions])
        estimates = {name: predict(features) for name, predict in predictors.items()
                     if enabled is None or name in enabled}
        target = table.numeric_features(frame.loc[labels], args.sia_columns).astype(np.float32)
        return {name: table.score(estimate, target) for name, estimate in estimates.items()}

    return evaluate


def rates(tree):
    if isinstance(tree[0], dict):
        return {key: rates([x[key] for x in tree]) for key in tree[0] if all(x[key] is not None for x in tree)}
    return dict(mean=float(np.mean(tree)), std=float(np.std(tree)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('repo', 'data-root', 'evidence', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--mode', required=True, choices=('images', 'tabular'))
    parser.add_argument('--retry-unverified-tabular', action='store_true')
    parser.add_argument('--validation-only', action='store_true')
    parser.add_argument('--alternate-validation', type=Path)
    parser.add_argument('--tabpfn-weights', type=Path)
    parser.add_argument('--tabpfn-sha256')
    args = parser.parse_args()
    if args.retry_unverified_tabular and args.mode != 'tabular':
        parser.error('Tabular retry is only available in tabular mode')
    if args.tabpfn_weights:
        if args.mode != 'tabular' or args.retry_unverified_tabular:
            parser.error('TabPFN uses a separate tabular validation')
        if not args.tabpfn_weights.is_file() or checksum(args.tabpfn_weights) != args.tabpfn_sha256:
            parser.error('Provide the existing regression checkpoint and its frozen SHA-256')
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TABPFN_DISABLE_TELEMETRY'] = '1'
    if (args.validation_only or args.alternate_validation) and not (args.retry_unverified_tabular or args.tabpfn_weights):
        parser.error('Alternate validation requires a single isolated reproduction group')
    if args.validation_only and args.alternate_validation:
        parser.error('Freeze and score in separate invocations')
    if os.getenv('CUDA_VISIBLE_DEVICES') != '' or os.nice(0) < 10:
        parser.error('Run with CUDA disabled and low CPU priority')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        result = run(args)
    with args.output.open('x', encoding='utf-8') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')


def run(args):
    roots = [args.repo / 'fm_sia/cddpm', args.repo / 'scripts', args.repo]
    sys.path[:0] = [str(path.resolve()) for path in roots]
    directory = Path(__file__).resolve().parent
    from clinical_features import EYE_SIGN, PRE_VECTOR, prepare_clinical_features
    from dataloader import center_crop, fit_image_stats, read_raw_map
    from metrics import MetricAccumulator
    from patient_cv import _labels_and_groups, _validate_splits
    import geometry
    load_source('model.preop_vector_source', directory / 'preop_vector_source.py')
    import validate_residual as individual

    lock = read_json(args.evidence)
    for name, expected in lock['sources'].items():
        if checksum(directory / name) != expected:
            raise ValueError(f'Frozen source differs: {name}')
    excel = args.data_root / 'paired_dataset.xlsx'
    splits = args.data_root / 'patient_10fold_splits.json'
    if checksum(excel) != lock['data'] or checksum(splits) != lock['splits']:
        raise ValueError('Data manifest differs from archived validation')
    values = SimpleNamespace(data_root=args.data_root, **lock['config'])
    values.tabpfn_weights = args.tabpfn_weights
    values.tabular_models = {'XGBoost', 'TabM'} if args.retry_unverified_tabular else None
    if args.tabpfn_weights:
        values.tabular_models = {'TabPFN-2.5'}
    frame = pd.read_excel(excel)
    labels, patients, fingerprint = _labels_and_groups(frame)
    split = read_json(splits)
    _validate_splits(split, labels, patients, fingerprint, 42, 10)
    versions = {'numpy': np.__version__, 'torch': torch.__version__}
    if args.mode == 'tabular':
        sys.modules['fm_sia.research.individual_controls.validate_residual'] = individual
        import validate_tabular as table

        versions.update({name: importlib.metadata.version(name) for name in
                         ('tabm', 'rtdl-num-embeddings', 'scikit-learn', 'xgboost-cpu')})
        try:
            versions['xgboost'] = importlib.metadata.version('xgboost')
        except importlib.metadata.PackageNotFoundError:
            pass
        if args.tabpfn_weights:
            versions['tabpfn'] = importlib.metadata.version('tabpfn')
        expected = lock['tabular_hyperparameters']
        assert (table.TABM, table.RIDGE, table.XGB) == (expected['tabm'], expected['ridge'], expected['xgboost'])
        if args.tabpfn_weights:
            assert table.TABPFN == expected['tabpfn']
        procedures = ['tabular']
    else:
        import validate_atlas as atlas

        translation = load_source('frozen_translation', directory / 'evaluate.py')
        atlas.__dict__.update(center_crop=center_crop, fit_image_stats=fit_image_stats,
                              read_raw_map=read_raw_map, MetricAccumulator=MetricAccumulator)
        for name in ('CENTER_COLUMNS', 'GRID_SIZE', 'translate'):
            atlas.__dict__[name] = getattr(geometry, name)
        geometry.geometry_audit()
        procedures = ['individual', 'translation', 'atlas']
    data = frame.set_index('label_index')
    fitted_by_fold = []
    validation = []
    for fold, normalization in zip(split['folds'][:3], lock['normalization'], strict=True):
        fitted = {}
        if args.mode == 'tabular':
            fitted['tabular'] = fit_tabular(table, values, fold, data)
        else:
            estimates = {}
            for surface in ('FRONT', 'BACK'):
                norm_args = SimpleNamespace(data_root=args.data_root, input_maps=[surface], output_maps=[surface],
                                            image_size=128, invalid_zero=False)
                estimates[surface] = fit_image_stats(norm_args, fold['train'])
            if estimates['FRONT'] != normalization:
                raise ValueError('Frozen train normalization differs')
            ind_args = SimpleNamespace(**(vars(values) | {'conditions': [*values.conditions, *PRE_VECTOR, EYE_SIGN]}))
            ind_data = prepare_clinical_features(frame, ind_args.conditions).set_index('label_index')
            fitted = {'individual': fit_individual(individual, ind_args, fold, ind_data, patients, normalization),
                      'translation': fit_translation(translation, values, fold, data, estimates),
                      'atlas': fit_atlas(atlas, values, fold, data, patients, estimates)}
        fitted_by_fold.append(fitted)
        validation.append({mode: fitted[mode]('val') for mode in procedures})
        print(f"Validation fold {fold['fold']} reproduced", flush=True)
    validation_keys = {'atlas': 'scores', 'translation': 'methods', 'individual': 'metrics'}
    source_digest = checksum(Path(__file__))
    evidence_digest = checksum(args.evidence)
    remote_lock = None
    if args.alternate_validation:
        remote_lock = read_json(args.alternate_validation)
        if (remote_lock['partition'], remote_lock['locked_evidence_sha256'], remote_lock['evaluator_sha256'],
                remote_lock['remote_versions']) != ('val', evidence_digest, source_digest, versions):
            raise ValueError('Alternate snapshot does not match the frozen execution')
    audits = {}
    approved_models = {}
    for mode in procedures:
        audits[mode] = []
        for no, actual in enumerate(validation):
            observed = actual[mode]
            if remote_lock is not None:
                expected = remote_lock['validation_folds'][no][mode]
                limits = {key: 0 for key in lock['thresholds']}
            else:
                expected = lock['validation'][mode][no]
                limits = lock['thresholds']
            if mode == 'tabular':
                audits[mode].append({name: score_gate(scores, expected[name], limits)
                                     for name, scores in observed.items()})
            else:
                audits[mode].append(score_gate(observed[validation_keys[mode]], expected, limits))
        if mode == 'tabular':
            approved_models[mode] = sorted(name for name in validation[0][mode]
                                           if not any(fold[name] for fold in audits[mode]))
        else:
            approved_models[mode] = not any(audits[mode])
    tests = {}
    for mode, approved in approved_models.items() if not args.validation_only else ():
        if not approved:
            continue
        if mode == 'tabular':
            tests[mode] = [fitted[mode]('test', enabled=approved) for fitted in fitted_by_fold]
        else:
            tests[mode] = [fitted[mode]('test') for fitted in fitted_by_fold]
    validation_only_result = args.validation_only or (args.tabpfn_weights is not None and not tests)
    return dict(partition='val' if validation_only_result else 'test',
                locked_evidence_sha256=evidence_digest, evaluator_sha256=source_digest,
                alternate_validation_sha256=checksum(args.alternate_validation) if args.alternate_validation else None,
                remote_versions=versions, validation_folds=validation if validation_only_result else None,
                validation_gate=audits, approved_models=approved_models, test_folds=tests,
                test_aggregate={mode: rates([fold[validation_keys[mode]] if mode in validation_keys else fold
                                             for fold in rows]) for mode, rows in tests.items()},
                requested_but_unavailable=['TabPFN-2.5'] if args.mode == 'tabular' and not args.tabpfn_weights else [],
                tabpfn_weights_sha256=args.tabpfn_sha256,
                cpu_threads=torch.get_num_threads(), nice=os.nice(0), checkpoints=0)


if __name__ == '__main__':
    main()
