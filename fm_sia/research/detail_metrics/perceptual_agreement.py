"""Compare fixed image metrics with paired evidence on one fully evaluated partition."""

from math import isfinite, sqrt
from statistics import mean


# Orient all axes toward better reconstruction before ranking across methods.
IMAGE = {"lpips_alex": -1, "fid_2048": -1, "PSNR": 1, "SSIM": 1}
PAIRED = {"residual_skill": 1, "highpass_rmse_D": -1, "adjusted_accuracy": 1}


def _ranks(values):
    """Ascending midranks, starting at one."""
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for pos in range(i, j):
            result[order[pos]] = (i + 1 + j) / 2
        i = j
    return result


def _spearman(x, y):
    a, b = _ranks(x), _ranks(y)
    x0, y0 = mean(a), mean(b)
    denom = sqrt(sum((v - x0)**2 for v in a) * sum((v - y0)**2 for v in b))
    if not denom:
        return None
    return sum((v - x0) * (w - y0) for v, w in zip(a, b, strict=True)) / denom


def agreement(scores, baseline, joint):
    """Return rank correlations and overlap counts for one locked panel.

    scores maps each candidate ID to its unrounded, equally weighted fold means.
    baseline provides only the four image scores of preoperative map + mean change.
    joint contains the candidates improving both squared and high-pass error on
    every fold with the lower patient-bootstrap bound on corrected pairing > 0.5.
    The fixed baseline is excluded from the candidate ranks.
    """
    joint = set(joint)
    if not scores or not joint.issubset(scores):
        raise ValueError("Joint evidence must refer to the same nonempty panel")
    if not all(isfinite(row[k]) for row in scores.values() for k in (*IMAGE, *PAIRED)):
        raise ValueError("Use a complete matched panel for all metrics")
    if not all(isfinite(baseline[k]) for k in IMAGE):
        raise ValueError("Missing baseline score")
    answer = {}
    for metric, sign in IMAGE.items():
        xs = [sign * row[metric] for row in scores.values()]
        wins = {name for name, row in scores.items() if sign * (row[metric] - baseline[metric]) > 0}
        answer[metric] = dict(
            spearman={k: _spearman(xs, [direction * row[k] for row in scores.values()])
                      for k, direction in PAIRED.items()},
            better=len(wins),
            overlap=len(wins & joint),
            better_only=len(wins - joint),
            joint_only=len(joint - wins),
        )
    return answer
