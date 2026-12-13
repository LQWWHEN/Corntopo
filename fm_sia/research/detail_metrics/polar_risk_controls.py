"""Audit saved SIA decisions and compare one-component mean replacements."""

import numpy as np

from patient_ridge_scores import CONTROL, summarize


PARENT = "086"
RADIAL = "mean_magnitude"
DIRECTION = "mean_direction"


def controls(masses, stats, prediction, mean_vector):
    """Check continuous optimality independently using three risk values per interval."""
    p, a = np.split(np.asarray(masses, dtype=float), [32], axis=1)
    bins = stats["risk_bins"]
    edges = np.asarray(bins["edges"])
    origin = stats["polar_initial_phase"]
    if len(edges) != 33 or a.shape[1] != 36 or np.any(np.diff(edges) <= 0):
        raise ValueError("The registered supports have changed")
    for w in (p, a):
        if not np.isfinite(w).all() or np.any(w < 0):
            raise ValueError("Invalid probability")
        np.testing.assert_allclose(w.sum(1), 1., rtol=0, atol=1e-10)
    magnitude = np.linalg.norm(prediction, axis=1)
    if np.any(magnitude <= 1e-8):
        raise ValueError("A zero-length point needs an explicit axis convention")
    # Continuous radial CDF evaluated at the saved point.
    fraction = np.clip((magnitude[:, None] - edges[:-1]) / np.diff(edges), 0, 1)
    np.testing.assert_allclose((fraction*p).sum(1), .5, atol=1e-5, rtol=0)

    width = 2*np.pi/36
    phases = origin + width*np.arange(36)
    theta = np.arctan2(prediction[:, 1], prediction[:, 0])
    centers = (phases - origin) / width

    def distances(u):
        # Average absolute distance of a uniform interval to a point on the circle.
        d = np.abs((u[:, None] - centers + 18) % 36 - 18)
        return np.where(d < .5, .25 + d*d,
                        np.where(d > 17.5, 17.75 - (18 - d)**2, d))

    middle = a @ distances(centers).T
    left = a @ distances(centers - .5).T
    right = np.roll(left, -1, axis=1)
    quadratic = 2*(right + left - 2*middle)
    linear = right - left - quadratic
    u = np.divide(-linear, 2*quadratic, out=np.zeros_like(linear), where=quadratic > 0)
    u = np.clip(u, 0, 1)
    optimum = (left + u*(linear + u*quadratic)).min(1)
    observed = (distances((theta - origin) / width) * a).sum(1)
    np.testing.assert_allclose(observed, optimum, atol=2e-7, rtol=0)

    mean_r = p @ ((edges[1:] + edges[:-1]) / 2)
    z = a @ np.exp(1j*phases)
    mean_theta = np.where(np.abs(z) > 1e-10, np.angle(z), origin)
    mean_unit = np.column_stack((np.cos(mean_theta), np.sin(mean_theta)))
    np.testing.assert_allclose(mean_r[:, None]*mean_unit, mean_vector, atol=1e-7, rtol=1e-6)
    return {RADIAL: mean_r[:, None]*(prediction/magnitude[:, None]),
            DIRECTION: magnitude[:, None]*mean_unit, CONTROL: mean_r[:, None]*mean_unit}


def compare(folds, name):
    """Only one component changes for each primary contrast. Bootstrap by patient."""
    names = [PARENT, name, RADIAL, DIRECTION, CONTROL]
    out = summarize(folds, names, anchor=PARENT, trial=name, seed=92)
    # The radial and angular errors are marginal. The mean/mean control therefore
    # gives the same two marginal contrasts as the single-component replacements.
    aggregates = out["aggregates"]
    for control, k in ((RADIAL, "SIA_MAE"), (DIRECTION, "Axis_ge_0p1D_MAE_deg")):
        np.testing.assert_allclose(aggregates[control][k]["folds"],
                                   aggregates[CONTROL][k]["folds"], atol=1e-10, rtol=0)
    gains = out["gains_over"][CONTROL]
    for k in ("SIA_MAE", "Axis_ge_0p1D_MAE_deg"):
        gains[k]["supported"] = bool(gains[k]["ci95"][0] > 0 and sum(d > 0 for d in gains[k]["folds"]) >= 2)
    fields = ("aggregates", "gains_over", "both_clinical_means", "patients", "bootstrap_draws", "seed")
    return {key: out[key] for key in fields}
