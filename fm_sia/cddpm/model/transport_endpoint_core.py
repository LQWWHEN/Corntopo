"""First-order differentiable native power endpoints for the three matched branches."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from model.transport_geometry import device_coordinates, index_grid, stationary_velocity_modes

ENDPOINT_METHODS = ('transport', 'linear', 'additive')
TRANSPORT_STEPS = 8


@dataclass(frozen=True)
class Geometry:
    pre_D: Tensor
    valid: Tensor
    origin_rc: Tensor
    velocity_modes: Tensor
    additive_modes: Tensor
    grad_pre_xy: Tensor
    stencil: Tensor
    source_basis: Tensor
    source_rank: Tensor
    spacing_mm: float


@dataclass(frozen=True)
class Endpoint:
    power_D: Tensor
    departure_rc: Tensor
    geometric_change_D: Tensor
    raw_source_change_D: Tensor
    source_change_D: Tensor
    valid: Tensor
    reliable_path: Tensor


def _central_gradient(field, complete, spacing_mm):
    dx = field[:, 1:-1, 2:] - field[:, 1:-1, :-2]
    dy = field[:, :-2, 1:-1] - field[:, 2:, 1:-1]
    xy = torch.stack((F.pad(dx, (1, 1, 1, 1)), F.pad(dy, (1, 1, 1, 1))), dim=-1)
    return torch.where(complete[..., None], xy / (2 * spacing_mm), 0.)


@torch.no_grad()
def prepare_geometry(pre_D, valid, *, spacing_mm=.1, vertex_rc=(64., 64.), radius_mm=4.):
    """Cache geometry from fixed physical FRONT [B,H,W] and boolean preoperative support."""
    if (pre_D.ndim != 3 or pre_D.shape != valid.shape or min(pre_D.shape) == 0
            or min(pre_D.shape[1:]) < 3 or valid.dtype != torch.bool or pre_D.device != valid.device
            or pre_D.dtype not in (torch.float32, torch.float64) or spacing_mm <= 0 or radius_mm <= 0):
        raise ValueError('Expected matched [B,H,W] float32/64 FRONT and bool masks on a physical grid')
    if not bool(torch.isfinite(pre_D[valid]).all()):
        raise ValueError('Observed preoperative power must be finite')
    batch, height, width = pre_D.shape
    shape = (height, width)
    mode_arrays = np.stack([stationary_velocity_modes(mask, spacing_mm, vertex_rc, radius_mm)
                            for mask in valid.cpu().numpy()])
    mode_geometry = torch.as_tensor(mode_arrays, device=pre_D.device)
    x, y = (coordinate / radius_mm for coordinate in device_coordinates(shape, spacing_mm, vertex_rc))
    scalars = np.stack((np.ones_like(x), x, y, x*x + y*y, x*x - y*y, 2*x*y))
    base = torch.as_tensor(scalars, dtype=pre_D.dtype, device=pre_D.device)
    modes = mode_geometry.to(pre_D.dtype)
    additive = base[None] * modes[:, :1, :, :, 0]
    origin = torch.as_tensor(index_grid(shape), dtype=pre_D.dtype, device=pre_D.device)
    stencil = F.pad(valid[:, 1:-1, 1:-1] & valid[:, 1:-1, :-2] & valid[:, 1:-1, 2:]
                    & valid[:, :-2, 1:-1] & valid[:, 2:, 1:-1], (1, 1, 1, 1))
    pre = torch.where(valid, pre_D, 0.)
    grad = _central_gradient(pre.double(), stencil, spacing_mm)
    templates = -torch.einsum('bkhwc,bhwc->bhwk', mode_geometry, grad).reshape(batch, height * width, 6)
    basis, singular, _ = torch.linalg.svd(templates, full_matrices=False)
    retained = singular > 1e-5 * singular[:, :1]
    basis = basis * retained[:, None] * stencil.reshape(batch, height * width, 1)
    return Geometry(pre, valid, origin.expand(batch, -1, -1, -1), modes, additive, grad.to(pre.dtype),
                    stencil, basis.to(pre.dtype), retained.sum(dim=1), spacing_mm)


def bounded_velocity(coefficients_mm, modes, limit_mm=.30):
    field = torch.einsum('bk,bkhwc->bhwc', coefficients_mm, modes)
    speed = torch.linalg.vector_norm(field, dim=-1).amax(dim=(1, 2), keepdim=True)
    return field * (limit_mm / speed.clamp_min(limit_mm))[..., None]


def _gather(field, valid, row, column):
    batch, height, width, _ = field.shape
    bounds = (row >= 0) & (row < height) & (column >= 0) & (column < width)
    eyes = torch.arange(batch, device=field.device)[:, None, None]
    row, column = row.clamp(0, height - 1), column.clamp(0, width - 1)
    seen = valid[eyes, row, column] & bounds
    return torch.where(seen[..., None], field[eyes, row, column], 0.), seen


def _line_value(a, b, valid_a, valid_b, fraction):
    selected_a, selected_b = (1 - fraction > 1e-12), (fraction > 1e-12)
    wa = torch.where(selected_a & valid_a, 1 - fraction, 0.)
    wb = torch.where(selected_b & valid_b, fraction, 0.)
    total = wa + wb
    reliable = (~selected_a | valid_a) & (~selected_b | valid_b) & (total > 0)
    value = (a * wa[..., None] + b * wb[..., None]) / torch.where(reliable, total, 1.)[..., None]
    return value, reliable


def _knot_slope(previous, center, next_, previous_ok, center_ok, next_ok):
    minus, plus = previous_ok & center_ok, next_ok & center_ok
    slopes = torch.where(minus[..., None], center - previous, 0.)
    slopes = slopes + torch.where(plus[..., None], next_ - center, 0.)
    count = minus.to(slopes.dtype) + plus.to(slopes.dtype)
    return slopes / count.clamp_min(1.)[..., None]


def sample_bilinear(field, valid, rc):
    """First-order sampling of [B,H,W,C] at [B,h,w,2], without wrapping or filling."""
    _, height, width, _ = field.shape
    finite = torch.isfinite(rc).all(dim=-1)
    safe = torch.where(finite[..., None], rc, 0.)
    row, column = safe.unbind(-1)
    inside = finite & (row >= 0) & (row <= height - 1) & (column >= 0) & (column <= width - 1)
    safe = torch.stack((row.clamp(0, height - 1), column.clamp(0, width - 1)), dim=-1)
    base = safe.detach().floor()
    knots = safe.detach() == base
    r, c = base.to(torch.long).unbind(-1)
    fr, fc = (torch.where(knots, safe.detach(), safe) - base).unbind(-1)

    p00, v00 = _gather(field, valid, r, c)
    p01, v01 = _gather(field, valid, r, c + 1)
    p10, v10 = _gather(field, valid, r + 1, c)
    p11, v11 = _gather(field, valid, r + 1, c + 1)
    weights = torch.stack(((1 - fr) * (1 - fc), (1 - fr) * fc, fr * (1 - fc), fr * fc), dim=-1)
    observed = torch.stack((v00, v01, v10, v11), dim=-1)
    positive = weights > 1e-12
    weights = torch.where(positive & observed, weights, 0.)
    total = weights.sum(dim=-1)
    reliable = inside & (~positive | observed).all(dim=-1) & (total > 0)
    pixels = torch.stack((p00, p01, p10, p11), dim=-2)
    sample = (pixels * weights[..., None]).sum(dim=-2) / torch.where(reliable, total, 1.)[..., None]

    # Replace the coordinate derivative only on grid knots. The correction's value is identically zero.
    if torch.is_grad_enabled() and rc.requires_grad:
        top, top_ok = _line_value(p00, p01, v00, v01, fc.detach())
        bottom, bottom_ok = _line_value(p10, p11, v10, v11, fc.detach())
        m0, mv0 = _gather(field, valid, r - 1, c)
        m1, mv1 = _gather(field, valid, r - 1, c + 1)
        above, above_ok = _line_value(m0, m1, mv0, mv1, fc.detach())
        slope_r = _knot_slope(above, top, bottom, above_ok, top_ok, bottom_ok)

        left, left_ok = _line_value(p00, p10, v00, v10, fr.detach())
        right, right_ok = _line_value(p01, p11, v01, v11, fr.detach())
        m0, mv0 = _gather(field, valid, r, c - 1)
        m1, mv1 = _gather(field, valid, r + 1, c - 1)
        before, before_ok = _line_value(m0, m1, mv0, mv1, fr.detach())
        slope_c = _knot_slope(before, left, right, before_ok, left_ok, right_ok)
        knot_delta = torch.where(knots, safe - safe.detach(), 0.)
        sample = sample + knot_delta[..., 0, None] * slope_r + knot_delta[..., 1, None] * slope_c
    return torch.where(reliable[..., None], sample, 0.), reliable


def _transport(geometry, velocity, source, steps):
    origin = geometry.origin_rc
    rc = origin
    rc_velocity = torch.stack((-velocity[..., 1], velocity[..., 0]), dim=-1) / geometry.spacing_mm
    motion_and_source = torch.cat((rc_velocity, source[..., None]), dim=-1)
    valid = geometry.valid
    reliable = valid
    accumulated = torch.zeros_like(source)
    step = 1. / steps
    for _ in range(steps):
        initial, ok_initial = sample_bilinear(rc_velocity, valid, rc)
        middle = rc - .5 * step * initial
        values, ok_middle = sample_bilinear(motion_and_source, valid, middle)
        reliable = reliable & ok_initial & ok_middle
        rc = rc - step * values[..., :2]
        accumulated = accumulated + step * values[..., 2]
    moved, ok_pre = sample_bilinear(geometry.pre_D[..., None], valid, rc)
    reliable = reliable & ok_pre
    change = torch.where(reliable, moved[..., 0] - geometry.pre_D, 0.)
    increment = torch.where(reliable, accumulated, source)
    departure = torch.where(reliable[..., None], rc, origin)
    return departure, change, increment, reliable


def project_endpoint_source(source_D, geometry):
    """Use a preoperative-only fixed orthogonal projector; gradients reach the source."""
    template = geometry.source_basis
    flat = source_D.reshape(source_D.shape[0], -1, 1)
    component = template @ (template.transpose(-2, -1) @ flat)
    return (flat - component).reshape_as(source_D)


def predict_endpoint(geometry, coefficients, source_D, mean_change_D, *, method='transport', steps=TRANSPORT_STEPS):
    """Six coefficients [B,6] plus a physical source [B,H,W]; M broadcasts over the batch."""
    if (coefficients.shape != (geometry.pre_D.shape[0], 6) or source_D.shape != geometry.pre_D.shape
            or type(steps) is not int or steps < 1):
        raise ValueError('Expected [B,6] coefficients, matched physical source and positive integer steps')
    valid = geometry.valid
    raw = torch.where(valid, source_D, 0.)
    departure, reliable = geometry.origin_rc, valid
    if method == 'additive':
        change = torch.einsum('bk,bkhw->bhw', coefficients, geometry.additive_modes)
    elif method == 'linear':
        velocity = bounded_velocity(coefficients, geometry.velocity_modes)
        change = -(velocity * geometry.grad_pre_xy).sum(dim=-1)
        grad_source = _central_gradient(raw, geometry.stencil, geometry.spacing_mm)
        raw = raw - .5 * (velocity * grad_source).sum(dim=-1)
    elif method == 'transport':
        velocity = bounded_velocity(coefficients, geometry.velocity_modes)
        departure, change, raw, reliable = _transport(geometry, velocity, raw, steps)
    else:
        raise ValueError(f'Unknown endpoint method {method!r}')
    source = project_endpoint_source(raw, geometry)
    baseline = torch.where(valid, mean_change_D, 0.)
    prediction = torch.where(valid, geometry.pre_D + baseline + change + source, 0.)
    return Endpoint(prediction, departure, change, raw, source, valid, reliable)
