"""Describe alignment using the already saved predictions, without model access."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

PRIMARY = ('SIA_MAE', 'Vector_RMSE', 'Axis_ge_0p1D_MAE_deg')


def describe(pred, target, metrics):
    """Compare observed pairing with all within-fold pairings, preserving marginals."""
    q = target.astype(np.float32).astype(np.float64)
    p = pred.astype(np.float64)
    true = np.hypot(*q.T)
    estimated = np.hypot(*p.T)
    magnitude = np.abs(estimated[:, None] - true[None, :])
    squared = np.square(p[:, None, :] - q[None, :, :]).sum(2)
    stable = true >= .1
    ps, qs = p[stable], q[stable]
    dot = ps @ qs.T
    cross = ps[:, 0, None] * qs[None, :, 1] - ps[:, 1, None] * qs[None, :, 0]
    angle = .5 * np.degrees(np.arctan2(np.abs(cross), dot))
    angle[np.hypot(*ps.T) <= 1e-8] = 90.
    observed = [magnitude.diagonal().mean(), np.sqrt(squared.diagonal().mean()), angle.diagonal().mean()]
    null = [magnitude.mean(), np.sqrt(squared.mean()), angle.mean()]
    out = {}
    for k, value, reference in zip(PRIMARY, observed, null):
        np.testing.assert_allclose(value, metrics[k], rtol=0., atol=1e-9)
        out[k] = dict(observed=float(value), unpaired=float(reference), delta=float(value - reference))
    return out


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(root, phase):
    path = root / (phase + '.json')
    report = json.loads(path.read_bytes())
    if report['phase'] != phase:
        raise ValueError('Unexpected phase')
    out = {}
    for arm, records in report['arms'].items():
        if [record['fold'] for record in records] != [1, 2, 3]:
            raise ValueError('Missing fold')
        rows = []
        for rec in records:
            file = root / phase / (arm + '_' + str(rec['fold']) + '.npz')
            if sha(file) != rec['prediction_sha256']:
                raise ValueError('Output archive changed')
            with np.load(file, allow_pickle=False) as z:
                rows.append(describe(z['prediction'], z['target'], rec['metrics']))
        out[arm] = rows
    return dict(source_sha256=sha(path), arms=out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('results', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    payload = {p: evaluate(args.results, p) for p in ('validation', 'test')}
    payload['source'] = sha(Path(__file__))
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    print('VERIFIED prediction alignment in both partitions')
