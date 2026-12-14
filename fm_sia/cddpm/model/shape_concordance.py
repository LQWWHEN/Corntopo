"""Agreement of cross-patient shape contrasts in the training fold."""

import torch


def paired_shape_loss(pred_D, target_D, pre, valid, reference):
    """Project out the constant field and preoperative difference on each common support.

    The final two entries of the training reference are the retained median and eye side.
    The prefix is a 0/1 training bank mask shared only by eyes from the same patient.
    """
    size = len(pre)
    if size < 2:
        return pred_D.sum() * 0.
    i, j = torch.triu_indices(size, size, 1, device=pre.device)
    side, keep = reference[:, -1], reference[:, :-2]
    eligible = (side[i] == side[j]) & (keep[i] != keep[j]).any(dim=1)
    mask = valid.flatten(1).bool()
    joint = mask[i] & mask[j]
    count = joint.sum(1, keepdim=True)
    eligible = eligible & (count[:, 0] > 1)
    count = count.to(pred_D).clamp_min(1)
    identity = torch.eye(size, device=pre.device, dtype=pred_D.dtype)
    contrast = identity[i] - identity[j]

    def centered(t):
        visible = torch.where(mask, t.flatten(1), 0.)
        delta = (contrast @ visible) * joint
        return (delta - delta.sum(1, keepdim=True) / count) * joint

    z = centered(pre)
    norm_sq = z.square().sum(1, keepdim=True)

    def shape(t):
        a = centered(t)
        coef = (a * z).sum(1, keepdim=True) / norm_sq.clamp_min(1e-12)
        return a - coef * z

    def energy(t):
        return t.square().sum(1) / count[:, 0]

    p, y = shape(pred_D), shape(target_D)
    signal = energy(y)
    loss = signal * energy(p-y) / (energy(p) + signal).clamp_min(1e-12)
    return (eligible * loss).sum() / eligible.sum().clamp_min(1)
