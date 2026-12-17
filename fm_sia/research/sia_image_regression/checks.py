"""Independent vector and periodic-axis checks, plus paired patient resampling."""
import numpy as np

from cohort import PROTOCOL as P


def errors(prediction, target):
    true = target.astype(np.float32).astype(np.float64)
    p = prediction.astype(np.float64)
    if not np.isfinite(p).all() or p.shape != true.shape or p.shape[1] != 2:
        raise ValueError('Invalid prediction array')
    radius = np.hypot(*true.T)
    estimate = np.hypot(*p.T)
    dot = (p * true).sum(1)
    cross = p[:, 0] * true[:, 1] - p[:, 1] * true[:, 0]
    angle = np.rad2deg(np.arctan2(np.abs(cross), dot)) / 2
    angle[estimate <= 1e-8] = 90.
    return estimate - radius, np.hypot(*(p - true).T), angle, radius


def verify(p, target, metrics):
    dr, dv, angle, radius = errors(p, target)
    check = dict(SIA_MAE=np.mean(np.abs(dr)), SIA_RMSE=np.sqrt(np.mean(dr**2)),
                 Vector_RMSE=np.sqrt(np.mean(dv**2)), Vector_MAE=np.mean(dv),
                 SIA_Bias=np.mean(dr))
    for k, mask in [('nonzero', radius > 1e-8), ('ge_0p1D', radius >= P['stable_D'])]:
        check[f'Axis_{k}_GT_count'] = int(mask.sum())
        check[f'Axis_{k}_undefined_pred_count'] = int((np.hypot(*p[mask].T) <= 1e-8).sum())
        check[f'Axis_{k}_MAE_deg'] = angle[mask].mean()
        check[f'Axis_{k}_RMSE_deg'] = np.sqrt(np.mean(angle[mask]**2))
    for k, v in check.items():
        np.testing.assert_allclose(metrics[k], v, rtol=0., atol=1e-9, err_msg=k)


def paired(entries):
    """Each fold is a (truth, group codes, ordered predictions) tuple, I then IC."""
    cfg = P['bootstrap']
    n = cfg['resamples']
    groups = np.unique(np.concatenate([g for _, g, _ in entries]))
    rng = np.random.default_rng(cfg['seed'])
    counts = rng.multinomial(len(groups), np.ones(len(groups)) / len(groups), size=n)
    rows = []
    for q, patients, predictions in entries:
        weights = counts[:, np.searchsorted(groups, patients)]
        weights = np.vstack((np.ones(len(q)), weights))
        summary = []
        for pred in predictions:
            dr, dv, angle, radius = errors(pred, q)
            stable = radius >= P['stable_D']
            num = weights @ np.stack((np.abs(dr), dv**2, angle * stable), 1)
            den = weights.sum(1)
            summary.append(np.column_stack((num[:, 0] / den, np.sqrt(num[:, 1] / den),
                                            num[:, 2] / (weights @ stable))))
        scores = np.stack(summary, 1)
        rows.append(scores[:, 1::2] - scores[:, ::2])
    rows = np.stack(rows)
    rows = np.concatenate((rows, rows.mean(2, keepdims=True)), axis=2)
    means = rows.mean(0)
    if not np.isfinite(means).all():
        raise ValueError('Empty bootstrap denominator')
    report = {}
    for i, method in enumerate([*P['methods'], 'macro']):
        report[method] = {}
        for j, metric in enumerate(cfg['primary']):
            interval = np.quantile(means[1:, i, j], [.025, .975])
            report[method][metric] = dict(delta=float(means[0, i, j]), interval=interval.tolist(),
                                          folds=rows[:, 0, i, j].tolist())
    return dict(patients=len(groups), patients_by_fold=[len(np.unique(g)) for _, g, _ in entries],
                paired=report)
