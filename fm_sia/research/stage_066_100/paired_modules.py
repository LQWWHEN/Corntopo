"""Pair fixed module controls with their full model, separately by partition."""
from math import isfinite
from statistics import mean, pstdev


IMAGE = ("PSNR", "SSIM", "RMSE", "MAE")
INDIVIDUAL = ("residual_skill", "highpass_rmse_D", "gradient_mae_D_per_pixel", "adjusted_accuracy")
CLINICAL = ("SIA_MAE", "SIA_RMSE", "Vector_RMSE", "Axis_ge_0p1D_MAE_deg", "Axis_nonzero_MAE_deg")
MAXIMIZE = {"PSNR", "SSIM", "residual_skill", "adjusted_accuracy"}


def compare(full, control, partition):
    """Return control minus full. Improvement counts refer to the full model.

    Coverage rows contain eyes, pixels, nonzero and stable ground-truth counts,
    followed by nonzero and stable undefined-prediction counts. The latter are
    outcomes. Never subset the cohort to match them across models.
    """
    if partition not in ("validation", "test"):
        raise ValueError("Request a single partition")
    a, b = full[partition], control[partition]
    for key in ("workbook_sha256", "split_sha256", "protocol"):
        if not a[key] or a[key] != b[key]:
            raise ValueError(f"Unpaired {key}")
    for side in (a, b):
        if side["fold_ids"] != [1, 2, 3] or len(side["folds"]) != 3 or len(side["coverage"]) != 3:
            raise ValueError("Expected folds 1, 2 and 3 in order")
    missing = []
    for ca, cb in zip(a["coverage"], b["coverage"]):
        if len(ca) != 6 or len(cb) != 6 or tuple(ca[:4]) != tuple(cb[:4]):
            raise ValueError("Unpaired eye, pixel or ground-truth axis coverage")
        missing.append((tuple(ca[4:]), tuple(cb[4:])))
    result = {}
    for k in IMAGE + INDIVIDUAL + CLINICAL:
        differences = [v[k] - u[k] for u, v in zip(a["folds"], b["folds"])]
        if not all(isfinite(d) for d in differences):
            raise ValueError(f"Undefined fold metric {k}")
        benefit = [-d if k in MAXIMIZE else d for d in differences]
        result[k] = dict(
            delta=tuple(differences), mean=mean(differences), sd=pstdev(differences),
            full_better=sum(d > 0 for d in benefit), ties=sum(d == 0 for d in benefit),
            control_better=sum(d < 0 for d in benefit),
        )
    return dict(partition=partition, undefined_axis=missing, metrics=result)
