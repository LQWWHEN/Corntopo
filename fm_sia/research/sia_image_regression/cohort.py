"""Patient-split SIA inputs. Read images and outcomes only for the requested role."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'cddpm'))
from dataloader import numeric_features, read_raw_map
from metrics import axis_metrics
from patient_cv import _labels_and_groups, _validate_splits

PROTOCOL = json.loads(Path(__file__).with_name('protocol.json').read_bytes())
SEED = PROTOCOL['seed']
STABLE = PROTOCOL['stable_D']
METRICS = PROTOCOL['validation_rank']


def digest(path):
    with Path(path).open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


class Cohort:
    def __init__(self, reference, locked):
        config = json.loads(reference.read_bytes())
        for key in ('input_maps', 'image_size', 'seed', 'conditions', 'sia_columns',
                    'epochs', 'batch_size', 'eval_every'):
            if config[key] != PROTOCOL[key]:
                raise ValueError(f'Incompatible reference {key}')
        if (config['k_folds'], config['use_ema'], config['invalid_zero'],
                config['strict_determinism']) != (3, False, False, True):
            raise ValueError('Check the fold, preprocessing and determinism protocol')
        self.root = Path(config['data_root'])
        self.excel = self.root / 'paired_dataset.xlsx'
        split = Path(config['split_file'])
        self.hashes = dict(workbook_sha256=digest(self.excel), split_sha256=digest(split))
        if self.hashes != locked or config['excel_sha256'] != self.hashes['workbook_sha256']:
            raise ValueError('Cohort changed')
        identity = [f'{side}_PATIENT_{field}' for side in ('pre', 'post')
                    for field in ('PatientID', 'LastName', 'FirstName', 'DateOfBirth')]
        frame = pd.read_excel(self.excel, usecols=['label_index', *identity])
        labels, self.patient, fingerprint = _labels_and_groups(frame)
        self.positions = {v: i for i, v in enumerate(labels, 1)}
        parts = json.loads(split.read_bytes())
        _validate_splits(parts, labels, self.patient, fingerprint, SEED, PROTOCOL['n_splits'])
        self.folds = {k['fold']: k for k in parts['folds'] if k['fold'] in PROTOCOL['folds']}
        if list(self.folds) != PROTOCOL['folds']:
            raise ValueError('Unexpected fold order')

    def read(self, fold, role):
        labels = self.folds[fold][role]
        selected = {self.positions[k] for k in labels}
        clinical, target = PROTOCOL['conditions'], PROTOCOL['sia_columns']
        data = pd.read_excel(self.excel, usecols=['label_index', *clinical, *target],
                             skiprows=lambda r: r != 0 and r not in selected)
        rows = data.set_index('label_index').loc[labels]
        pairs = [read_raw_map(self.root, 'FRONT', k, 'pre', PROTOCOL['image_size'], False)
                 for k in labels]
        power, mask = (np.stack(a) for a in zip(*pairs))
        return dict(power=power, mask=mask, c=numeric_features(rows, clinical),
                    q=numeric_features(rows, target), labels=labels,
                    groups=[self.patient[k] for k in labels])


def targets(q):
    radius = np.linalg.norm(q, axis=1)
    stable = radius >= STABLE
    direction = np.zeros_like(q)
    direction[stable] = q[stable] / radius[stable, None]
    return np.column_stack((radius, direction)), stable


def vector(raw):
    raw = np.asarray(raw, np.float64)
    if raw.ndim != 2 or raw.shape[1] != 3 or not np.isfinite(raw).all():
        raise ValueError('Invalid polar prediction')
    norm = np.linalg.norm(raw[:, 1:], axis=1, keepdims=True)
    unit = np.divide(raw[:, 1:], norm, out=np.zeros_like(raw[:, 1:]), where=norm > 1e-8)
    return np.maximum(0., raw[:, :1]) * unit


def score(predicted, target):
    q = np.asarray(target, np.float32).astype(np.float64)
    p = np.asarray(predicted, np.float64)
    dr = np.linalg.norm(p, axis=1) - np.linalg.norm(q, axis=1)
    dv = p - q
    return dict(SIA_MAE=float(np.abs(dr).mean()), SIA_RMSE=float(np.sqrt(np.mean(dr**2))),
                SIA_Bias=float(dr.mean()), Vector_MAE=float(np.linalg.norm(dv, axis=1).mean()),
                Vector_RMSE=float(np.sqrt(np.mean((dv**2).sum(1)))),
                DeltaX_MAE=float(np.abs(dv[:, 0]).mean()), DeltaY_MAE=float(np.abs(dv[:, 1]).mean()),
                **axis_metrics(p, q))
