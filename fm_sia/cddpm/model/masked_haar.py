"""Orthonormal Haar coefficients on a fixed preoperative pixel support."""

from typing import NamedTuple

import torch


class HaarLevel(NamedTuple):
    """Counts for top-left, top-right, bottom-left and bottom-right subtrees."""

    children: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    count: torch.Tensor
    child_capacity: int


class HaarSupport(NamedTuple):
    pre_mask: torch.Tensor
    levels: tuple[HaarLevel, ...]  # Fine to coarse, with one entry per set of 2×2 merges.

    @property
    def coarse_count(self):
        return self.levels[-1].count

    @property
    def block_size(self):
        return 2 ** len(self.levels)


class HaarCoefficients(NamedTuple):
    coarse: torch.Tensor
    details: tuple[torch.Tensor, ...]  # [B, C, 3, H, W], fine to coarse.


class HaarImageLoss(NamedTuple):
    loss: torch.Tensor
    pixel_mse: torch.Tensor
    fine_mse: torch.Tensor
    empty_eyes: torch.Tensor


def _children(field):
    return (field[..., ::2, ::2], field[..., ::2, 1::2],
            field[..., 1::2, ::2], field[..., 1::2, 1::2])


def _join_children(top_left, top_right, bottom_left, bottom_right):
    top = torch.stack((top_left, top_right), dim=-1)
    bottom = torch.stack((bottom_left, bottom_right), dim=-1)
    height, width = top_left.shape[-2:]
    return torch.stack((top, bottom), dim=-2).transpose(-3, -2).reshape(
        *top_left.shape[:-2], 2 * height, 2 * width)


def make_haar_support(pre_mask, levels=3):
    """Build one geometry from an unshifted [B, 1, H, W] preoperative mask."""
    if pre_mask.ndim != 4 or pre_mask.shape[1] != 1 or not pre_mask.shape[0]:
        raise ValueError('Expected a nonempty [B, 1, H, W] preoperative mask')
    if not isinstance(levels, int) or levels < 1:
        raise ValueError('Expected a positive integer number of Haar levels')
    block = 2 ** levels
    if any(size < block or size % block for size in pre_mask.shape[-2:]):
        raise ValueError('Spatial dimensions must be divisible by the coarsest Haar block size')
    known = pre_mask.bool()
    count = known.to(torch.int64)
    geometry = []
    for index in range(levels):
        children = _children(count)
        count = sum(children)
        geometry.append(HaarLevel(children, count, 4 ** index))
    return HaarSupport(known, tuple(geometry))


def _check_field(field, mask):
    if (field.ndim != 4 or field.shape[0] != mask.shape[0] or field.shape[-2:] != mask.shape[-2:]
            or field.device != mask.device or not torch.is_floating_point(field)):
        raise ValueError('Expected a floating-point field aligned with the Haar support')


def _weights(n_left, n_right, dtype):
    denominator = (n_left + n_right).clamp_min(1).to(dtype=dtype)
    return (torch.sqrt(n_left.to(dtype=dtype) / denominator),
            torch.sqrt(n_right.to(dtype=dtype) / denominator))


def _merge(left, right, n_left, n_right):
    alpha, beta = _weights(n_left, n_right, left.dtype)
    mean = alpha * left + beta * right
    detail = torch.where((n_left > 0) & (n_right > 0), beta * left - alpha * right, 0.)
    return mean, detail


def _unmerge(mean, detail, n_left, n_right):
    alpha, beta = _weights(n_left, n_right, mean.dtype)
    detail = torch.where((n_left > 0) & (n_right > 0), detail, 0.)
    return (torch.where(n_left > 0, alpha * mean + beta * detail, 0.),
            torch.where(n_right > 0, beta * mean - alpha * detail, 0.))


def _analyse_level(field, geometry):
    tl, tr, bl, br = _children(field)
    n_tl, n_tr, n_bl, n_br = geometry.children
    top, h_top = _merge(tl, tr, n_tl, n_tr)
    bottom, h_bottom = _merge(bl, br, n_bl, n_br)
    parent, vertical = _merge(top, bottom, n_tl + n_tr, n_bl + n_br)
    return parent, torch.stack((h_top, h_bottom, vertical), dim=2)


def synthesize_level(parent, details, geometry):
    """Expand one parent coefficient layer with top, bottom and vertical details."""
    _check_field(parent, geometry.count)
    if (details.shape != (*parent.shape[:2], 3, *parent.shape[-2:])
            or details.device != parent.device or details.dtype != parent.dtype):
        raise ValueError('Expected three Haar detail coefficients per parent and channel')
    mean = torch.where(geometry.count > 0, parent, 0.)
    h_top, h_bottom, vertical = details.unbind(dim=2)
    n_tl, n_tr, n_bl, n_br = geometry.children
    top, bottom = _unmerge(mean, vertical, n_tl + n_tr, n_bl + n_br)
    tl, tr = _unmerge(top, h_top, n_tl, n_tr)
    bl, br = _unmerge(bottom, h_bottom, n_bl, n_br)
    return _join_children(tl, tr, bl, br)


def haar_analysis(field, support):
    """Return one orthonormal coarse coefficient and three details per parent slot."""
    _check_field(field, support.pre_mask)
    value = torch.where(support.pre_mask, field, 0.)
    details = []
    for geometry in support.levels:
        value, band = _analyse_level(value, geometry)
        details.append(band)
    return HaarCoefficients(value, tuple(details))


def haar_synthesis(coefficients, support):
    """Reconstruct the native grid, with zero placeholders outside preoperative support."""
    value = coefficients.coarse
    for band, geometry in zip(reversed(coefficients.details), reversed(support.levels), strict=True):
        value = synthesize_level(value, band, geometry)
    return value


def coarse_moments(field, support):
    """Return per-block valid means in the input units, with zero for empty blocks."""
    _check_field(field, support.pre_mask)
    block = support.block_size
    height, width = support.coarse_count.shape[-2:]
    values = torch.where(support.pre_mask, field, 0.)
    total = values.reshape(*field.shape[:2], height, block, width, block).sum(dim=(-3, -1))
    return total / support.coarse_count.clamp_min(1)


def expand_coarse(coarse_mean, support):
    """Repeat each block mean over only its own valid preoperative leaves."""
    _check_field(coarse_mean, support.coarse_count)
    block = support.block_size
    field = coarse_mean.repeat_interleave(block, dim=-2).repeat_interleave(block, dim=-1)
    return torch.where(support.pre_mask, field, 0.)


def project_off_coarse(field, support):
    """Remove the preoperative-mask-weighted coarse-space projection."""
    coarse = expand_coarse(coarse_moments(field, support), support)
    return torch.where(support.pre_mask, field - coarse, 0.)


def _observed_coefficients(count, geometry):
    o_tl, o_tr, o_bl, o_br = _children(count)
    n_tl, n_tr, n_bl, n_br = geometry.children
    top, bottom = n_tl + n_tr, n_bl + n_br
    obs_top, obs_bottom = o_tl + o_tr, o_bl + o_br
    obs_parent = obs_top + obs_bottom
    allowed = torch.stack((
        (n_tl > 0) & (n_tr > 0) & (obs_top == top),
        (n_bl > 0) & (n_br > 0) & (obs_bottom == bottom),
        (top > 0) & (bottom > 0) & (obs_parent == geometry.count),
    ), dim=2)
    return allowed, obs_parent


def _common_observation(support, observed_mask):
    if observed_mask.shape != support.pre_mask.shape or observed_mask.device != support.pre_mask.device:
        raise ValueError('Expected one observation mask per eye aligned to the preoperative mask')
    return support.pre_mask & observed_mask.bool()


def _observed_levels(common, levels):
    count = common.to(torch.int64)
    for geometry in levels:
        allowed, count = _observed_coefficients(count, geometry)
        yield allowed


def detail_observability(support, observed_mask):
    """Return [B, 1, 3, H, W] masks for fully observed detail slots, fine to coarse."""
    common = _common_observation(support, observed_mask)
    return tuple(_observed_levels(common, support.levels))


def _common_domain(error_D, support, observed_mask):
    _check_field(error_D, support.pre_mask)
    if error_D.shape != support.pre_mask.shape:
        raise ValueError('Haar image supervision requires a single error image per eye')
    return _common_observation(support, observed_mask)


def _fine_energy(observed_error, support, common):
    if len(support.levels) < 2:
        raise ValueError('The auxiliary loss requires both finest Haar levels')
    energy = observed_error.new_zeros(len(observed_error))
    value = observed_error
    levels = support.levels[:2]
    for geometry, allowed in zip(levels, _observed_levels(common, levels), strict=True):
        value, band = _analyse_level(value, geometry)
        energy = energy + torch.where(allowed, band, 0.).square().sum(dim=(1, 2, 3, 4))
    return energy


def fine_observed_sse(error_D, support, observed_mask):
    """Return unnormalized squared detail error per eye on fully observed subtrees."""
    common = _common_domain(error_D, support, observed_mask)
    return _fine_energy(torch.where(common, error_D, 0.), support, common)


def haar_image_loss(error_D, support, observed_mask):
    """Average per-eye physical pixel MSE plus 0.25 times eligible fine energy per common pixel."""
    common = _common_domain(error_D, support, observed_mask)
    error = torch.where(common, error_D, 0.)
    counts = common.sum(dim=(1, 2, 3))
    nonempty = (counts > 0).sum().clamp_min(1)
    denominator = counts.clamp_min(1)
    pixel = (error.square().sum(dim=(1, 2, 3)) / denominator).sum() / nonempty
    fine = (_fine_energy(error, support, common) / denominator).sum() / nonempty
    return HaarImageLoss(pixel + .25 * fine, pixel, fine, (counts == 0).sum())
