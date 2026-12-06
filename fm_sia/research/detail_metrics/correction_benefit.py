"""Paired eye-level correction benefits and patient-cluster summaries."""

import numpy as np


CATEGORIES = ('zero', 'wrong_direction', 'overshoot', 'improved', 'positive_direction_tie')
ABS_TOL_D2 = 1e-12
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 78


def score_eye(prediction, target, reference, common):
    """Return one eye's unweighted pixel means in squared diopters."""
    domain = np.asarray(common, dtype=bool)
    fields = tuple(np.asarray(field, dtype=np.float64) for field in (prediction, target, reference))
    if any(field.shape != domain.shape for field in fields) or not domain.any():
        raise ValueError('Expected aligned images and a nonempty common domain')
    pred, truth, base = (field[domain] for field in fields)
    if not all(np.isfinite(field).all() for field in (pred, truth, base)):
        raise ValueError('Images must be finite on their common domain')
    d, r = pred - base, truth - base
    alignment = float(np.mean(d * r))
    amplitude = float(np.mean(np.square(d)))
    baseline = float(np.mean(np.square(r)))
    error = float(np.mean(np.square(truth - pred)))
    gain = 2 * alignment - amplitude
    tolerance = max(ABS_TOL_D2, 64 * np.finfo(np.float64).eps * max(baseline, error, 2 * abs(alignment), amplitude))
    if abs(gain - (baseline - error)) > tolerance:
        raise ValueError('Paired squared-error identity failed')
    if amplitude == 0:
        category = 'zero'
    elif alignment <= 0:
        category = 'wrong_direction'
    elif gain < -tolerance:
        category = 'overshoot'
    elif gain > tolerance:
        category = 'improved'
    else:
        category = 'positive_direction_tie'
    return dict(category=category, gain_D2=gain, reference_MSE_D2=baseline,
                alignment_D2=alignment, correction_MSE_D2=amplitude, error_MSE_D2=error,
                closure_D2=gain - (baseline - error))


def patient_matrix(eye_rows, patient):
    """Average contribution and each eye-category indicator within each patient."""
    keys = ('gain_D2', 'reference_MSE_D2', 'alignment_D2', 'correction_MSE_D2', 'error_MSE_D2')
    if len(eye_rows) != len(patient) or not len(patient):
        raise ValueError('Expected one patient reference per scored eye')
    groups, index = np.unique(patient, return_inverse=True)
    eye_values = np.array([[*(row[key] for key in keys), *(row['category'] == cat for cat in CATEGORIES)]
                           for row in eye_rows], dtype=np.float64)
    values = np.zeros((len(groups), eye_values.shape[1]), dtype=np.float64)
    np.add.at(values, index, eye_values)
    values /= np.bincount(index)[:, None]
    return groups, values


def outcomes(values, counts):
    """Fold-local patient-equal outcomes for one or more bootstrap weight vectors."""
    avg = counts @ values / counts.sum(axis=-1, keepdims=True)
    denom = counts.sum(axis=-1)
    fractions = avg[..., 5:]
    gain, baseline = avg[..., 0], avg[..., 1]
    with np.errstate(divide='ignore', invalid='ignore'):
        skill = np.where(baseline > 0, gain / baseline, np.nan)
    return dict(gain_D2=gain, reference_MSE_D2=baseline, skill=skill,
                alignment_D2=avg[..., 2], correction_MSE_D2=avg[..., 3], error_MSE_D2=avg[..., 4],
                eye_benefit=fractions[..., 3], eye_harm=fractions[..., 1] + fractions[..., 2],
                patient_benefit=(counts @ (values[:, 0] > ABS_TOL_D2)) / denom,
                patient_harm=(counts @ (values[:, 0] < -ABS_TOL_D2)) / denom,
                **{cat: fractions[..., i] for i, cat in enumerate(CATEGORIES)})


def concentration(gains):
    """Sensitivity to the largest contributors within a fold of equal patients."""
    n = len(gains)
    if not n:
        raise ValueError('No patients in fold')
    gains = np.sort(np.asarray(gains, dtype=np.float64))
    k = (n + 9) // 10
    positive = gains[gains > ABS_TOL_D2]
    negative = gains[gains < -ABS_TOL_D2]
    gross = float(positive.sum())
    return dict(median_patient_gain_D2=float(np.median(gains)), top_fraction_requested=0.1,
                top_count=k, gross_positive_D2_per_patient=gross / n,
                gross_negative_D2_per_patient=float(-negative.sum() / n),
                top_gross_positive_share=float(positive[-k:].sum() / gross) if gross else None,
                remove_largest_gain_D2=float(gains[:-1].mean()) if n > 1 else None,
                remove_top_gain_D2=float(gains[:-k].mean()) if n > k else None)


def bootstrap_counts(patient_folds):
    """Use the same resampled patient multiplicity in every appearance and model."""
    patients = np.unique(np.concatenate(patient_folds))
    n = len(patients)
    draws = np.random.default_rng(BOOTSTRAP_SEED).multinomial(n, np.full(n, 1.0 / n), size=BOOTSTRAP_DRAWS)
    counts = [draws[:, np.searchsorted(patients, members)] for members in patient_folds]
    keep = np.logical_and.reduce([fold.sum(axis=1) > 0 for fold in counts])
    return n, [fold[keep] for fold in counts]


def finite(value):
    return float(value) if np.isfinite(value) else None


def interval(values):
    values = np.asarray(values, dtype=np.float64)
    return [finite(value) for value in np.quantile(values, [0.025, 0.975])] if len(values) and np.isfinite(values).all() else None


def summarize(patient_folds, method_folds):
    """Summarize fixed-fold scores with shared draws and no patient-level output."""
    n, clustered = bootstrap_counts(patient_folds)
    point_counts = [np.ones(len(members)) for members in patient_folds]
    fold_tables, summary, simulations = {}, {}, {}
    for method, folds in method_folds.items():
        point = [outcomes(values, weights) for values, weights in zip(folds, point_counts, strict=True)]
        trial = [outcomes(values, weights) for values, weights in zip(folds, clustered, strict=True)]
        simulations[method] = {key: np.mean([row[key] for row in trial], axis=0) for key in point[0]}
        summary[method] = {key: dict(mean=finite(np.mean([row[key] for row in point])),
                                    ci95=interval(simulations[method][key])) for key in point[0]}
        concentrated = [concentration(values[:, 0]) for values in folds]
        for key in ('median_patient_gain_D2', 'gross_positive_D2_per_patient', 'gross_negative_D2_per_patient',
                    'top_gross_positive_share', 'remove_largest_gain_D2', 'remove_top_gain_D2'):
            values = [row[key] for row in concentrated]
            summary[method][key] = dict(mean=float(np.mean(values)) if all(v is not None for v in values) else None)
        fold_tables[method] = [{**{key: finite(value) for key, value in score.items()}, **extra}
                               for score, extra in zip(point, concentrated, strict=True)]
    comparisons = {}
    first = next(iter(method_folds))
    for method in method_folds:
        if method == first:
            continue
        comparisons[f'{method}_minus_{first}'] = {
            key: dict(mean=summary[method][key]['mean'] - summary[first][key]['mean'],
                      ci95=interval(simulations[method][key] - simulations[first][key]))
            for key in ('gain_D2', 'skill', 'eye_benefit', 'eye_harm', 'patient_benefit', 'patient_harm')
            if summary[method][key]['mean'] is not None and summary[first][key]['mean'] is not None}
    return dict(bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=BOOTSTRAP_DRAWS,
                complete_draws=len(clustered[0]), distinct_patients=n, folds=fold_tables,
                summary=summary, paired_vs_first=comparisons)
