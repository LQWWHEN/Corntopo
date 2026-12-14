"""Use paired optical change only to build training targets for the polar head."""
import math

import numpy as np
import torch

from dataloader import numeric_features, read_raw_map
from model.paired_polar import training_groups


def ring_design():
    """Intercept, tilt and double-angle modes on two annuli at the native sampling."""
    y, x = np.mgrid[-64:64, -64:64]
    r = np.hypot(x, y)
    u, v = x / np.maximum(r, 1.), -y / np.maximum(r, 1.)
    design = np.stack((np.ones_like(u), u, v, u*u - v*v, 2*u*v), axis=-1)
    return design, ((r > 0) & (r < 15), (r >= 15) & (r < 30))


def optical_change(pre, post, common, basis):
    """Discard the optical teacher, never the training eye, if a ring is unresolved."""
    design, rings = basis
    modes = []
    for ring in rings:
        keep = common & ring
        if keep.sum() < design.shape[-1]:
            return np.full(4, np.nan)
        change = post[keep].astype(np.float64) - pre[keep]
        coefs, _, rank, _ = np.linalg.lstsq(design[keep], change, rcond=1e-4)
        if rank < design.shape[-1]:
            return np.full(4, np.nan)
        modes.extend(coefs[-2:])
    return np.asarray(modes)


def patient_neighbours(features, patient):
    """At most one eligible eye per other patient, with ties in frozen training order."""
    valid = np.isfinite(features).all(1)
    for i, x in enumerate(features):
        if not valid[i]:
            yield np.empty(0, dtype=int)
            continue
        others = np.flatnonzero(valid & (patient != patient[i]))
        d2 = np.sum((features[others] - x)**2, axis=1)
        order = others[np.argsort(d2, kind='stable')]
        _, first = np.unique(patient[order], return_index=True)
        yield order[np.sort(first)]


def _proxy_errors(q, candidates, threshold):
    """In-sample supervision diagnostic. Both summaries exclude the query patient."""
    r = np.linalg.norm(candidates, axis=1)
    radial = abs(float(np.median(r)) - float(np.linalg.norm(q)))
    stable = r >= threshold
    if np.linalg.norm(q) < threshold:
        return radial, None
    if not stable.any():
        return radial, 90.
    direction = (candidates[stable] / r[stable, None]).mean(0)
    if np.linalg.norm(direction) <= 1e-8:
        return radial, 90.
    cross = q[0]*direction[1] - q[1]*direction[0]
    return radial, .5 * math.degrees(math.atan2(abs(cross), np.dot(q, direction)))


def training_targets(features, patient, q, threshold):
    """Keep only the training neighbourhood, per-eye vectors and a presence bit."""
    order = list(patient_neighbours(features, np.asarray(patient)))
    size = [math.isqrt(len(members)) for members in order]
    targets = np.zeros((len(order), max(1, max(size)), 3), dtype=np.float32)
    diagnostic = {}
    for kind in ('all', 'near'):
        radial, axis = [], []
        for i, (indices, k) in enumerate(zip(order, size, strict=True)):
            if not k:
                continue
            if kind == 'near':
                indices = indices[:k]
                targets[i, :k, :2] = q[indices]
                targets[i, :k, 2] = 1
            r, a = _proxy_errors(q[i], q[indices], threshold)
            radial.append(r)
            if a is not None:
                axis.append(a)
        diagnostic[kind] = dict(radial_n=len(radial), stable_n=len(axis),
                                radial_mae=float(np.mean(radial)) if radial else None,
                                stable_mae_deg=float(np.mean(axis)) if axis else None)
    return targets, dict(partition='train', eyes=len(q), hard_only=size.count(0),
                         minimum_k=min(size), maximum_k=max(size), **diagnostic)


def optical_supervision(args, frame, labels):
    """Read measured maps and outcomes from the same outer training partition only."""
    groups = training_groups(frame, labels)
    rows = frame.set_index('label_index').loc[labels]
    q = numeric_features(rows, args.sia_columns).astype(np.float32)
    basis = ring_design()
    changes = []
    for label in labels:
        pre, a = read_raw_map(args.data_root, 'FRONT', label, 'pre', args.image_size, args.invalid_zero)
        post, b = read_raw_map(args.data_root, 'FRONT', label, 'post', args.image_size, args.invalid_zero)
        changes.append(optical_change(pre, post, a & b, basis))
    targets, diagnostic = training_targets(np.stack(changes), [int(groups[l]) for l in labels],
                                           q, args.axis_loss_min_magnitude)
    return dict(zip(labels, targets, strict=True)), diagnostic


def _blend(point, donors, keep):
    count = keep.sum(1)
    average = (donors * keep).sum(1) / count.clamp_min(1)
    return torch.where(count > 0, (2 * point + average) / 3, point)


def neighbour_loss(magnitude, phase, target, neighbours, reference_D, minimum_D):
    """A majority point mass preserves the radial median and bounds the phase shift."""
    if neighbours is None:
        raise ValueError('Missing training-only optical neighbours')
    donor, present = neighbours[:, :, :2], neighbours[:, :, 2].bool()
    radius, lengths = target.norm(dim=-1), donor.norm(dim=-1)
    radial = _blend((magnitude - radius).abs(), (magnitude[:, None] - lengths).abs(), present)
    stable = (radius >= minimum_D) & (radius > 1e-8)
    other = present & (lengths >= minimum_D) & (lengths > 1e-8)
    label = torch.atan2(target[:, 1], target[:, 0])
    angles = torch.atan2(donor[:, :, 1], donor[:, :, 0])
    axis = _blend(1 - (phase - label).cos(), 1 - (phase[:, None] - angles).cos(), other)
    return radial.mean() / reference_D, (stable * axis).sum() / stable.sum().clamp_min(1)
