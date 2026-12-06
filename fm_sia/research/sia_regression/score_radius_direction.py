"""Score a frozen radius-by-direction panel from aligned double-angle vectors."""

from itertools import product

import numpy as np


def norm(q):
    return np.linalg.norm(q, axis=1)


def unit(q, radius):
    return np.divide(q, radius[:, None], out=np.zeros_like(q), where=radius[:, None] > 0)


def exchange(radius_q, direction_q, native, epsilon):
    height, length = norm(radius_q), norm(direction_q)
    missing = length <= epsilon
    if native:
        return radius_q, missing, np.zeros_like(missing)
    value = height[:, None] * unit(direction_q, length)
    return np.where(missing[:, None], 0., value), missing, missing & (height > 0)


def case_errors(prediction, truth, protocol):
    rhat, r = norm(prediction), norm(truth)
    delta = rhat - r
    vector = prediction - truth
    msvec = np.square(vector).sum(1)
    radial = np.square(delta)
    angular = r * rhat * np.square(unit(prediction, rhat) - unit(truth, r)).sum(1)
    np.testing.assert_allclose(msvec, radial + angular, rtol=1e-11, atol=1e-12)
    qp, qt = [np.degrees(np.arctan2(q[:, 1], q[:, 0])) * .5 % 180 for q in (prediction, truth)]
    difference = np.abs(qp - qt)
    epsilon = protocol['axis_epsilon_D']
    usable = (r > epsilon) & (rhat > epsilon)
    angle = np.minimum(difference, 180 - difference)
    penalized = np.where(usable, angle, protocol['undefined_axis_error_degrees'])
    metrics = dict(SIA_MAE=np.abs(delta), SIA_RMSE=radial, SIA_Bias=delta,
                   Vector_RMSE=msvec, Vector_MSE=msvec, Vector_MAE=np.sqrt(msvec),
                   DeltaX_MAE=np.abs(vector[:, 0]), DeltaY_MAE=np.abs(vector[:, 1]),
                   Radial_MSE=radial, Angular_MSE=angular)
    axis = {'nonzero': r > epsilon, 'ge_0p1D': r >= protocol['stable_truth_threshold_D']}
    for suffix, eligible in axis.items():
        prefix = f'Axis_{suffix}_'
        metrics[prefix + 'MAE_deg'] = np.where(eligible, penalized, np.nan)
        metrics[prefix + 'RMSE_deg'] = np.where(eligible, np.square(penalized), np.nan)
        metrics[prefix + 'defined_MAE_deg'] = np.where(eligible & usable, angle, np.nan)
    return metrics, axis, usable


def summarize(metrics, axis, usable, mask):
    result = {}
    for key, values in metrics.items():
        available = values[mask & np.isfinite(values)]
        if len(available):
            score = np.mean(available)
            result[key] = float(np.sqrt(score) if 'RMSE' in key else score)
        else:
            result[key] = None
    for suffix, eligible in axis.items():
        prefix = f'Axis_{suffix}_'
        count = int((eligible & mask).sum())
        result[prefix + 'GT_count'] = count
        result[prefix + 'coverage'] = count / int(mask.sum()) if mask.any() else None
        result[prefix + 'undefined_pred_count'] = int((eligible & mask & ~usable).sum())
    return result


def panel(q_by_source, truth, protocol):
    r = norm(truth)
    cuts = protocol['true_radius_breakpoints_D']
    pred = norm(q_by_source['069'])
    e, low = protocol['predicted_069_radius_axis_breakpoints_D']
    stable = r >= protocol['stable_truth_threshold_D']
    strata = {f'truth_radius_bin_{i}':m for i, m in enumerate(np.digitize(r, cuts) == np.arange(4)[:, None])}
    strata.update({'069_undefined':stable & (pred <= e), '069_low':stable & (pred > e) & (pred < low),
                   '069_ge_0p1D':stable & (pred >= low)})
    common_directions = np.logical_and.reduce([norm(q) > e for q in q_by_source.values()])
    whole = np.full(len(truth), True)
    combinations, contributions = {}, {}
    for radius, direction in product(protocol['models_in_both_axes'], repeat=2):
        key = f'{radius}/{direction}'
        q, absent, dropped = exchange(q_by_source[radius], q_by_source[direction], radius == direction, e)
        errors, axis, usable = case_errors(q, truth, protocol)
        contributions[key] = errors
        combinations[key] = dict(metrics=summarize(errors, axis, usable, whole),
                                 direction_source_undefined=int(absent.sum()), crossing_zero_fallback=int(dropped.sum()),
                                 complete_direction_eyes=int(common_directions.sum()),
                                 complete_direction_metrics=summarize(errors, axis, usable, common_directions),
                                 strata={name:dict(eyes=int(mask.sum()), metrics=summarize(errors, axis, usable, mask))
                                         for name, mask in strata.items()})
    return combinations, contributions


def contrast_keys(donor):
    swap_radius, swap_angle = f'{donor}/069', f'069/{donor}'
    baseline = f'{donor}/{donor}'
    return [(swap_radius, '069/069'), (swap_angle, '069/069'), (swap_radius, baseline), (swap_angle, baseline)]


def bootstrap(contributions, patient_groups, protocol):
    groups = sorted({pid for fold in patient_groups for pid in fold})
    index = {p: i for i, p in enumerate(groups)}
    indices = [np.array([index[p] for p in fold]) for fold in patient_groups]
    rng = np.random.default_rng(protocol['bootstrap_seed'])
    weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=protocol['bootstrap_draws'])
    result = {}
    for donor in protocol['primary_donors']:
        for left, right in contrast_keys(donor):
            measures = {}
            for key in protocol['paired_interval_endpoints']:
                estimates, draws = [], []
                for records, row in zip(contributions, indices, strict=True):
                    a, b = records[left][key], records[right][key]
                    if not np.array_equal(np.isfinite(a), np.isfinite(b)):
                        raise ValueError('Paired comparison eligibility differs')
                    ok = np.isfinite(a)
                    v = (a - b)[ok]
                    estimates.append(float(v.mean()) if len(v) else None)
                    n = np.bincount(row[ok], minlength=len(groups))
                    total = np.bincount(row[ok], weights=v, minlength=len(groups))
                    count = weights @ n
                    values = np.divide(weights @ total, count, out=np.full(len(weights), np.nan), where=count > 0)
                    draws.append(values)
                aggregate = np.mean(draws, axis=0)
                usable = aggregate[np.isfinite(aggregate)]
                ci = np.percentile(usable, protocol['bootstrap_percentiles']).tolist() if len(usable) else None
                value = float(np.mean(estimates)) if all(v is not None for v in estimates) else None
                measures[key] = dict(mean=value, fold_differences=estimates, percentile_95=ci, valid_draws=len(usable))
            result[f'{left} minus {right}'] = measures
    return {'unique_patients':len(groups),'comparisons':result}
