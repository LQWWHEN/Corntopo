"""Predict a nonnegative median from an ordered regression of soft threshold indicators."""

import torch

BINS = 32


def cumulative_targets(radius):
    """A fixed physical scale avoids using held-out magnitudes to choose thresholds."""
    unit = radius / (1. + radius)
    j = torch.arange(1, BINS, device=radius.device, dtype=radius.dtype)
    return (j + .5 - BINS * unit).clamp(0., 1.)


def rearranged_cdf(interior):
    """Monotone rearrangement, with a small uniform component for strict increase."""
    y = interior.clamp(0., 1.).sort(dim=-1, stable=True).values
    t = torch.arange(1, BINS, dtype=y.dtype, device=y.device) / BINS
    mixed = y + (t - y) / BINS
    return torch.cat((torch.zeros_like(y[..., :1]), mixed, torch.ones_like(y[..., :1])), dim=-1)


def conditional_median(interior):
    """Invert the continuous piecewise linear CDF, then undo r/(1 D+r)."""
    cdf = rearranged_cdf(interior)
    left, right = cdf[..., :-1], cdf[..., 1:]
    fraction = ((.5 - left) / (right - left)).clamp(0., 1.)
    unit = fraction.mean(dim=-1)
    return unit / (1. - unit)
