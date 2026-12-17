"""Three-fold fixed controls. Freeze all validation choices before any Test scoring."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TIMM_FUSED_ATTN', '0')
import numpy as np
import torch
from scipy.stats import rankdata

from checks import paired, verify
from cohort import Cohort, PROTOCOL as P, digest, score
from estimators import NEURAL, fit, infer, seed_fold
from features import ASSETS, encoder

FOLDS = P['folds']
ARMS = {m + '_' + v: (m, v) for m in P['methods'] for v in P['modalities']}
EPOCHS = [1, *range(P['eval_every'], P['epochs'] + 1, P['eval_every'])]
HERE = Path(__file__).resolve().parent


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def summarize(results):
    out = {}
    for arm, records in results.items():
        if [r['fold'] for r in records] != FOLDS:
            raise ValueError('Incomplete fold set')
        out[arm] = {}
        for k in records[0]['metrics']:
            values = [r['metrics'][k] for r in records]
            if not any(v is None for v in values):
                out[arm][k] = dict(mean=float(np.mean(values)), sd=float(np.std(values)), folds=values)
    return out


def decision(report):
    if report['phase'] != 'validation' or list(report['arms']) != list(ARMS):
        raise ValueError('Expected all prespecified validation arms')
    selected = {}
    for a, folds in report['arms'].items():
        selected[a] = []
        for f in folds:
            expected = EPOCHS if ARMS[a][0] in NEURAL else [0]
            if [r['epoch'] for r in f['history']] != expected:
                raise ValueError('Incomplete fit history')
            best = min(f['history'], key=lambda x: x['metrics'][P['checkpoint_key']])
            if f['metrics'] != best['metrics'] or f['epoch'] != best['epoch']:
                raise ValueError('Wrong validation choice')
            selected[a].append({k: f[k] for k in ('fold', 'epoch', 'model_sha256')})
    scores = summarize(report['arms'])
    ranks = np.mean([rankdata([scores[a][k]['mean'] for a in ARMS], method='average')
                     for k in P['validation_rank']], axis=0)
    rank = {a: float(ranks[i]) for i, a in enumerate(ARMS)}
    order = sorted(ARMS, key=lambda a: (rank[a], scores[a]['Vector_RMSE']['mean'],
                                        scores[a]['SIA_MAE']['mean'], a))
    return dict(selected=selected, average_rank=rank, validation_order=order,
                test_arms=list(ARMS), tuning_allowed=False)


def pin(batch):
    h = hashlib.sha256()
    for k in ('power', 'mask', 'c', 'q'):
        h.update(np.ascontiguousarray(batch[k]).tobytes())
    return h.hexdigest()


def save_predictions(path, batch, p):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, prediction=p, target=batch['q'],
                        patient=np.asarray(batch['groups']), labels=np.asarray(batch['labels']))
    with np.load(path, allow_pickle=False) as z:
        for name, src in [('prediction', p), ('target', batch['q']),
                          ('patient', batch['groups']), ('labels', batch['labels'])]:
            np.testing.assert_array_equal(z[name], src)
    return digest(path)


class Run:
    def __init__(self, root, reference, manifest, assets):
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA research host required')
        self.root, self.assets = root, assets
        self.manifest = digest(manifest)
        spec = read(manifest)
        if (spec['protocol_sha256'] != digest(HERE / 'protocol.json')
                or spec['reference_sha256'] != digest(reference)):
            raise ValueError('Plan or reference mismatch')
        self.cohort = Cohort(reference, spec['cohort'])
        self.models = {}
        self.cache = {}

    def visual(self, method):
        if method not in ASSETS:
            return None
        if method not in self.models:
            self.models[method] = encoder(method, self.assets, P['asset_sha256'])
        return self.models[method]

    def data(self, fold, part):
        if (fold, part) not in self.cache:
            self.cache[fold, part] = self.cohort.read(fold, part)
        return self.cache[fold, part]

    def weights(self, arm, fold):
        return self.root / 'temporary' / f'{arm}_{fold}.pkl'

    def predictions(self, phase, arm, fold):
        return self.root / phase / f'{arm}_{fold}.npz'

    def record(self, phase, arm, fold):
        return self.root / phase / f'{arm}_{fold}.json'

    def status(self, phase, arm, fold, epoch):
        dump(self.root / 'status.json', dict(phase=phase, arm=arm, fold=fold,
                                            epoch=epoch, timestamp=time.time()))

    def validation(self):
        if (self.root / 'validation.json').exists():
            raise FileExistsError('Validation already closed')
        (self.root / 'temporary').mkdir(parents=True, exist_ok=True)
        for arm, (method, modality) in ARMS.items():
            for fold in FOLDS:
                path = self.record('validation', arm, fold)
                weights = self.weights(arm, fold)
                if path.exists():
                    rec = read(path)
                    if rec['manifest'] != self.manifest or digest(weights) != rec['model_sha256']:
                        raise ValueError('Cannot reuse inconsistent validation fit')
                    continue
                start = time.perf_counter()
                self.status('validation', arm, fold, 0)
                train, val = self.data(fold, 'train'), self.data(fold, 'val')
                state, pred, history, epoch = fit(
                    method, modality, train, val, fold, self.visual(method),
                    lambda e: self.status('validation', arm, fold, e))
                temp = weights.with_suffix('.partial')
                with temp.open('wb') as f:
                    pickle.dump(state, f, protocol=5)
                temp.replace(weights)
                metrics = score(pred, val['q'])
                verify(pred, val['q'], metrics)
                file_hash = save_predictions(self.predictions('validation', arm, fold), val, pred)
                dump(path, dict(manifest=self.manifest, arm=arm, fold=fold, epoch=epoch,
                                history=history, metrics=metrics, model_sha256=digest(weights),
                                train_n=len(train['q']), n=len(pred), train_pin=pin(train),
                                validation_pin=pin(val), prediction_sha256=file_hash,
                                parameters=state.get('parameter_count'), seconds=time.perf_counter() - start))
                del state
        report = self.report('validation')
        report['decision'] = decision(report)
        dump(self.root / 'validation.json', report)

    def checkpoint(self, arm, record):
        # Deserialization is confined to this run's own hash-bound fit.
        path = self.weights(arm, record['fold'])
        if digest(path) != record['model_sha256']:
            raise ValueError('Selected model changed')
        with path.open('rb') as f:
            state = pickle.load(f)
        if (state['method'], state['modality'], state['fold']) != (*ARMS[arm], record['fold']):
            raise ValueError('Weight identity mismatch')
        return state

    def predict(self, arm, record, role):
        fold = record['fold']
        seed_fold(fold)
        state = self.checkpoint(arm, record)
        data = self.data(fold, role)
        return infer(state, data, self.visual(state['method']))

    def clean_verified(self, arm, records, freeze_hash):
        for rec in records:
            fold = rec['fold']
            receipt = read(self.record('test', arm, fold))
            path = self.predictions('test', arm, fold)
            if (receipt['freeze_sha256'] != freeze_hash or receipt['model_sha256'] != rec['model_sha256']
                    or digest(path) != receipt['prediction_sha256']):
                raise ValueError('Test receipt mismatch')
            with np.load(path, allow_pickle=False) as z:
                verify(z['prediction'], z['target'], receipt['metrics'])
        for rec in records:
            weights = self.weights(arm, rec['fold'])
            if weights.exists():
                if digest(weights) != rec['model_sha256']:
                    raise ValueError('Unexpected model file')
                weights.unlink()
        dump(self.root / 'test' / f'{arm}_cleanup.json', dict(arm=arm, folds=FOLDS,
                                                             freeze_sha256=freeze_hash, remaining=0))

    def test(self, freeze, expected):
        if digest(freeze) != expected or (self.root / 'test.json').exists():
            raise ValueError('Missing approved freeze or completed Test')
        locked = read(freeze)
        vpath = self.root / 'validation.json'
        validation = read(vpath)
        if (locked['manifest'] != self.manifest or validation['manifest'] != self.manifest
                or locked['validation_sha256'] != digest(vpath)
                or locked['decision'] != decision(validation)):
            raise ValueError('Validation lock mismatch')
        for arm, records in validation['arms'].items():
            complete = [self.record('test', arm, f).is_file() for f in FOLDS]
            if not all(complete):
                # All three validation replays must pass before opening this arm's Test.
                for rec in records:
                    fold = rec['fold']
                    self.status('replay', arm, fold, rec['epoch'])
                    val = self.data(fold, 'val')
                    if pin(val) != rec['validation_pin']:
                        raise ValueError('Validation population changed')
                    pred = self.predict(arm, rec, 'val')
                    path = self.predictions('validation', arm, fold)
                    if digest(path) != rec['prediction_sha256']:
                        raise ValueError('Validation outputs changed')
                    with np.load(path, allow_pickle=False) as z:
                        np.testing.assert_allclose(pred, z['prediction'], rtol=0., atol=1e-7)
                    verify(pred, val['q'], rec['metrics'])
                for done, rec in zip(complete, records):
                    if done:
                        continue
                    fold = rec['fold']
                    self.status('test', arm, fold, rec['epoch'])
                    test = self.data(fold, 'test')
                    pred = self.predict(arm, rec, 'test')
                    metrics = score(pred, test['q'])
                    verify(pred, test['q'], metrics)
                    file_hash = save_predictions(self.predictions('test', arm, fold), test, pred)
                    dump(self.record('test', arm, fold),
                         dict(manifest=self.manifest, freeze_sha256=expected, arm=arm, fold=fold,
                              epoch=rec['epoch'], model_sha256=rec['model_sha256'], replay=True,
                              metrics=metrics, prediction_sha256=file_hash, test_pin=pin(test), n=len(pred)))
            self.clean_verified(arm, records, expected)
        report = self.report('test')
        if list((self.root / 'temporary').iterdir()):
            raise ValueError('Temporary files remain')
        report.update(freeze_sha256=expected, remaining_models=0)
        dump(self.root / 'test.json', report)

    def report(self, phase):
        arms = {a: [] for a in ARMS}
        entries = []
        for f in FOLDS:
            batch = self.data(f, 'val' if phase == 'validation' else 'test')
            predictions = []
            for a in ARMS:
                rec = read(self.record(phase, a, f))
                path = self.predictions(phase, a, f)
                if ((rec['arm'], rec['fold'], rec['manifest']) != (a, f, self.manifest)
                        or digest(path) != rec['prediction_sha256'] or rec[phase + '_pin'] != pin(batch)):
                    raise ValueError('Partition receipt mismatch')
                with np.load(path, allow_pickle=False) as z:
                    for key, field in [('target', 'q'), ('patient', 'groups'), ('labels', 'labels')]:
                        np.testing.assert_array_equal(z[key], batch[field])
                    pred = z['prediction']
                    verify(pred, batch['q'], rec['metrics'])
                    predictions.append(pred)
                arms[a].append(rec)
            entries.append((batch['q'], np.asarray(batch['groups']), predictions))
        return dict(phase=phase, manifest=self.manifest, arms=arms, summary=summarize(arms),
                    contrasts=paired(entries))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('job', choices=['check', 'validation', 'test'])
    for key in ['manifest', 'reference', 'output', 'assets']:
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--freeze', type=Path)
    p.add_argument('--expected')
    args = p.parse_args()
    run = Run(args.output, args.reference, args.manifest, args.assets)
    if args.job == 'check':
        seed_fold(1)
        for method in ASSETS:
            run.visual(method)
        print('VERIFIED protocol, splits and two fixed encoders', flush=True)
    elif args.job == 'validation':
        run.validation()
    else:
        if not args.expected or not args.freeze:
            p.error('Test requires an externally frozen validation decision')
        run.test(args.freeze, args.expected)


if __name__ == '__main__':
    main()
