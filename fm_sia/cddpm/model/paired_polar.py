"""Supervise absolute SIA and relative changes across different patients in a batch."""

import numpy as np
import torch

from patient_cv import _labels_and_groups


def training_groups(frame, labels):
    """Use the split's identity linkage, then keep only fold-local equality codes."""
    _, patient, _ = _labels_and_groups(frame)
    seen = {patient[label] for label in labels}
    if seen.intersection(patient[label] for label in patient.keys() - set(labels)):
        raise ValueError('A patient spans training and held-out partitions')
    codes = {}
    return {label: np.asarray(codes.setdefault(patient[label], len(codes)), dtype=np.int64)
            for label in labels}


def _anchored(error, eligible, different, penalty):
    """Keep the total slope bound per eligible eye equal to the pointwise bound."""
    edges = different & eligible[:, None] & eligible[None, :]
    count = eligible.sum().to(error)
    # Each undirected edge consumes this much of each endpoint's pointwise weight.
    edge_weight = .5 / (count - 1).clamp_min(1)
    anchor = eligible.to(error) - edges.sum(1).to(error) * edge_weight
    pair = penalty(error[:, None] - error[None, :])
    # Each edge occurs in both orientations.
    return ((anchor * penalty(error)).sum() + .5 * edge_weight * (edges * pair).sum()) / count.clamp_min(1)


def paired_polar_loss(magnitude, phase, target, groups, reference_D, minimum_D):
    if groups is None or groups.shape != magnitude.shape:
        raise ValueError('A fold-local patient group is required per training eye')
    different = groups[:, None] != groups[None, :]
    radius = target.norm(dim=-1)
    radial = _anchored((magnitude - radius) / reference_D, torch.ones_like(radius, dtype=torch.bool),
                       different, torch.abs)
    phase_error = phase - torch.atan2(target[:, 1], target[:, 0])
    stable = (radius >= minimum_D) & (radius > 1e-8)
    return radial, _anchored(phase_error, stable, different, lambda x: 1 - x.cos())
