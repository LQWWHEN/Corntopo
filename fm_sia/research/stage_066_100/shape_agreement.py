"""Recover the energy and alignment of adjusted power-change contrasts from fold summaries."""
from math import isclose, isfinite, sqrt
from statistics import mean


def derive(fold, name="model"):
    """All moments give equal weight to each qualifying pair within one fold."""
    m = fold["methods"]
    truth = m["oracle"]["mean_margin_D2"]
    if not (truth > 0 and isclose(truth, m["fixed_mean_change"]["pair_shape_RMSE_D"]**2, rel_tol=1e-10)):
        raise ValueError("Check the common support and reference energies")
    row = m[name]
    margin = row["mean_margin_D2"]
    error = row["pair_shape_RMSE_D"]**2
    power = error - truth + 2*margin
    if not all(map(isfinite, (truth, power, margin, error))) or power < -1e-11 or margin**2 > power*truth + 1e-10:
        raise ValueError("Pair moments do not form a valid Gram matrix")
    # Squaring a stored RMSE can turn exact zero energy into a small positive roundoff term.
    power = 0. if power <= 1e-12 else power
    ratio = sqrt(power/truth)
    return dict(accuracy=row["accuracy"], rmse=sqrt(error), gain=1-error/truth,
                agreement=2*margin/(power+truth), amplitude_ratio=ratio,
                amplitude_gap=abs(ratio-1), alignment=margin/sqrt(power*truth) if power else None,
                observed_energy=truth, predicted_energy=power, inner_product=margin)


def initial_comparison(trial, parent):
    """Inputs are the three ordered fold summaries in the same partition."""
    if len(trial) != 3 or len(parent) != 3:
        raise ValueError("Expected paired folds 1–3")
    if not all(isclose(a["observed_energy"], b["observed_energy"], rel_tol=1e-10)
               for a,b in zip(trial,parent)):
        raise ValueError("Observed contrasts differ")
    rows = {"gain":[x["gain"] for x in trial]}
    for key in ("gain","agreement"):
        rows["delta_"+key] = [a[key]-b[key] for a,b in zip(trial,parent)]
    flags = {key:mean(v)>0 and sum(x>0 for x in v)>=2 for key,v in rows.items()}
    return dict(folds=rows, criteria=flags, supports_improvement=all(flags.values()))
