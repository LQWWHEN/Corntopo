"""Select three distinct ablation anchors solely from group-frozen validation rows."""

from math import isfinite
from statistics import mean


IMAGE = ("PSNR", "SSIM", "RMSE", "MAE", "highpass_rmse_D", "adjusted_accuracy")
MAGNITUDE = ("SIA_MAE", "SIA_RMSE")
DIRECTION = ("Axis_ge_0p1D_MAE_deg", "Vector_RMSE")
METRICS = IMAGE + MAGNITUDE + DIRECTION
MAXIMIZE = {"PSNR", "SSIM", "adjusted_accuracy"}
ROLES = ("joint", "image", "sia")


def rank_rows(rows):
    """Compute midranks among admissible group representatives. Lower is better."""
    values = {}
    for name, metrics in rows.items():
        if set(metrics) != set(METRICS) or not all(isfinite(v) for v in metrics.values()):
            raise ValueError("Require the same complete validation endpoints for every representative")
        values[name] = {k: (-v if k in MAXIMIZE else v) for k, v in metrics.items()}
    result = {}
    for name, v in values.items():
        ranks = {}
        for k, score in v.items():
            better = sum(row[k] < score for row in values.values())
            tied = sum(row[k] == score for row in values.values())
            ranks[k] = better + (tied + 1) / 2
        image, magnitude, direction = (mean(ranks[k] for k in block)
                                       for block in (IMAGE, MAGNITUDE, DIRECTION))
        result[name] = dict(metric_ranks=ranks, image=image, magnitude=magnitude, direction=direction,
                            joint=mean((image, magnitude, direction)), sia=mean((magnitude, direction)))
    return result


def choose(groups):
    """Input is a validation-only view of all 35 frozen decisions; omit no proposal."""
    if set(groups) != {f"{i:03d}" for i in range(66, 101)}:
        raise ValueError("Close all initial proposals through 100 before choosing anchors")
    formal, near = {}, {}
    for group, row in groups.items():
        if (set(row) != {"partition", "group_closed", "selected_id", "tier", "validation"}
                or row["partition"] != "validation" or row["group_closed"] is not True):
            raise ValueError("Require a closed validation-only decision view")
        name = row["selected_id"]
        if name is None:
            if row["validation"] is not None or row["tier"] is not None:
                raise ValueError("Do not substitute a different trial for an unselected group")
            continue
        if name not in {group, *(f"{group}_{k}" for k in range(1, 6))}:
            raise ValueError("Representative and proposal differ")
        if row["tier"] == "formal":
            formal[name] = row["validation"]
        elif row["tier"] == "one_or_two_missed":
            near[name] = row["validation"]
        else:
            raise ValueError("Unknown selection tier")
    pool = formal if len(formal) >= len(ROLES) else {**formal, **near}
    if len(pool) < len(ROLES):
        raise ValueError("Insufficient validation representatives")
    ranks = rank_rows(pool)
    selected = {}
    for role in ROLES:
        available = set(pool) - set(selected.values())
        selected[role] = min(available, key=lambda n: (
            n not in formal, ranks[n][role], ranks[n]["joint"],
            max(ranks[n][k] for k in ("image", "magnitude", "direction")), n,
        ))
    return dict(selected=selected, ranks=ranks, eligible=sorted(pool),
                expanded_to_near=len(formal) < len(ROLES))
