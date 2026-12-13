"""Compare a learned polar ridge readout with its fixed control and parent on aligned eyes."""

import numpy as np

DRAWS = 2000
SEED = 89
ANCHOR = '084_4'
CONTROL = 'fixed'
TRIAL = '089'


def eye_rows(predicted, observed):
    """Sufficient columns for patient resampling without retaining identifiers."""
    p, y = (np.asarray(q, dtype=np.float64) for q in (predicted, observed))
    if (p.ndim != 2 or p.shape[1] != 2 or p.shape != y.shape
            or not np.isfinite(p).all() or not np.isfinite(y).all()):
        raise ValueError('Expected paired finite physical double-angle vectors')
    r, t = [np.linalg.norm(q, axis=1) for q in (p, y)]
    difference = r - t
    vector_sq = np.sum((p - y)**2, axis=1)
    # Absolute angle in the double-angle representation divided by two.
    determinant = p[:, 0]*y[:, 1] - p[:, 1]*y[:, 0]
    axis_error = np.degrees(np.arctan2(np.abs(determinant), np.sum(p*y, axis=1))) * .5
    undefined = r <= 1e-8
    axis_error[undefined] = 90.
    nonzero, stable = t > 1e-8, t >= .1
    return np.column_stack([np.ones_like(t), r, t, r*r, t*t, r*t, np.abs(difference),
                            difference**2, vector_sq, nonzero, nonzero*axis_error, stable, stable*axis_error,
                            nonzero & undefined, stable & undefined])


def reduce_totals(totals):
    """No intercept or slope is fitted. Centering only decomposes the observed squared error."""
    n, r, t, rr, tt, rt, absolute, squared, vec, nz, nz_err, stable, stable_err, nz_missing, st_missing = (
        np.moveaxis(totals, -1, 0))
    if (n <= 0).any() or (stable <= 0).any():
        raise ValueError('Patient draw has no observations or stable axes')
    var_y = tt / n - (t / n)**2
    var_p = np.maximum(0., rr / n - (r / n)**2)
    cov = rt / n - (r / n) * (t / n)
    if (var_y <= 0).any():
        raise ValueError('A constant truth cannot measure the centered gain')
    bias = (r - t) / n
    centered = (2*cov - var_p) / var_y
    if not np.allclose(squared / n, bias**2 + var_y * (1 - centered), atol=1e-12, rtol=1e-10):
        raise ValueError('The magnitude decomposition does not reconcile')
    return dict(SIA_MAE=absolute/n, SIA_RMSE=np.sqrt(squared/n), Vector_RMSE=np.sqrt(vec/n),
                Axis_nonzero_MAE_deg=nz_err/nz, Axis_ge_0p1D_MAE_deg=stable_err/stable,
                centered_gain=centered, spread_ratio=np.sqrt(var_p / var_y), bias=bias,
                abs_bias=np.abs(bias), covariance_gain=2*cov/var_y, spread_cost=var_p/var_y,
                n=n, nonzero=nz, stable=stable, undefined=nz_missing, stable_undefined=st_missing)


def summarize(folds, names, *, anchor=ANCHOR, trial=TRIAL, seed=SEED):
    """Each fold contains a patient ID per eye, a truth matrix and a mapping of predictions."""
    if len(folds) != 3 or len(set(names)) != len(names) or not {anchor, CONTROL, trial} <= set(names):
        raise ValueError('Need three matched folds and both clinical comparators')
    patients = sorted({p for ids, _, _ in folds for p in ids})
    index = {p:i for i,p in enumerate(patients)}
    counts = len(patients)
    sums = np.zeros((3, counts, len(names), 15))
    for i, (ids, truth, predictions) in enumerate(folds):
        if len(ids) != len(truth) or set(names) != set(predictions):
            raise ValueError('Missing eyes or predictions')
        columns = np.stack([eye_rows(predictions[n], truth) for n in names], axis=1)
        np.add.at(sums[i], [index[p] for p in ids], columns)
    rows = reduce_totals(sums.sum(axis=1))
    weights = np.random.default_rng(seed).multinomial(counts, np.full(counts, 1/counts), size=DRAWS)
    joint = np.einsum('bp,fpmd->bfmd', weights, sums, optimize=True)
    draws = reduce_totals(joint)

    def describe(raw, resampled):
        low, high = np.quantile(resampled.mean(1), [.025, .975])
        return dict(folds=raw.tolist(), mean=float(raw.mean()), sd=float(raw.std()), ci95=[float(low),float(high)])

    summary = {}
    for j, name in enumerate(names):
        summary[name] = {k:describe(raw[:, j], draws[k][:, :, j]) for k,raw in rows.items()}
    gains = {}
    for other in (anchor, CONTROL):
        i, j = names.index(trial), names.index(other)
        difference = {}
        for key in ('centered_gain', 'SIA_MAE', 'Axis_ge_0p1D_MAE_deg', 'Vector_RMSE'):
            sign = 1 if key == 'centered_gain' else -1
            difference[key] = describe(sign * (rows[key][:, i] - rows[key][:, j]),
                                       sign * (draws[key][:, :, i] - draws[key][:, :, j]))
        gains[other] = difference

    def positive(record):
        return record['ci95'][0] > 0 and sum(v > 0 for v in record['folds']) >= 2

    recovery = positive(summary[trial]['centered_gain']) and positive(gains[anchor]['centered_gain'])
    adaptive = (positive(gains[CONTROL]['centered_gain']) and gains[CONTROL]['SIA_MAE']['mean'] > 0)
    clinical = all(gains[anchor][k]['mean'] > 0 for k in ('SIA_MAE','Axis_ge_0p1D_MAE_deg'))
    return dict(aggregates=summary, gains_over=gains, individual_gain=recovery, adaptive_gain=adaptive,
                both_clinical_means=clinical, patients=counts, bootstrap_draws=DRAWS, seed=seed)
