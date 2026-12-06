"""Conditional flow on fully observed native windows with matched graph arms."""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from model.fm_sia import JointFlowMatching, fixed_sia_noise
from model.graph_flow_geometry import (
    ARMS, DRAW, RADIUS, SIDE, SPACING, complete_window_ids, native_boundary_distance,
    visible_window_ids, window_topology,
)
from model.transport_geometry import device_coordinates
from model.unet import ClinicalConditionEncoder, ClinicalFusion


WIDTH = 16
FLOW_STEPS = 16
EVAL_SOURCES = 4
PIXELS = SIDE * SIDE
MAX_BATCH_NODES = 4096


@dataclass(frozen=True)
class EyeSupport:
    mask: np.ndarray
    native_pixels: np.ndarray
    distance: np.ndarray
    windows: tuple


@lru_cache(maxsize=128)
def eye_support(key):
    mask = np.frombuffer(key, dtype=bool).reshape(SIDE, SIDE)
    return EyeSupport(mask, np.flatnonzero(mask), native_boundary_distance(mask).ravel().astype(np.float32),
                      visible_window_ids(mask))


@dataclass(frozen=True)
class PreparedEyes:
    eyes: tuple
    base: tuple
    point_index: tuple
    local_features: Tensor
    global_features: Tensor
    q: Tensor


@dataclass(frozen=True)
class PackedWindows:
    pixels: Tensor
    points: Tensor
    eyes: Tensor
    neighbors: Tensor
    edge_features: Tensor
    active_edges: Tensor
    slots: Tensor
    blend: Tensor
    loss_weight: Tensor


def _pack(items, context, device):
    fields = [[] for _ in range(9)]
    offset = 0
    for eye, window, weight in items:
        pixels, neighbors = window.pixels, window.neighbors
        n = len(pixels)
        lookup = context.point_index[eye]
        distance = context.eyes[eye].distance
        source = pixels[neighbors]
        dx = (source % SIDE - pixels[:, None] % SIDE) * (SPACING / RADIUS)
        dy = (pixels[:, None] // SIDE - source // SIDE) * (SPACING / RADIUS)
        receiver_boundary = np.broadcast_to(distance[pixels, None], neighbors.shape)
        edge_features = np.stack((dx, dy, window.distances / RADIUS, receiver_boundary / RADIUS,
                                  distance[source] / RADIUS), axis=-1).astype(np.float32, copy=False)
        native_indices = eye * PIXELS + pixels
        for dst, src in zip(fields, (native_indices, lookup[pixels] + context.base[eye], np.full(n, eye),
                                     offset + neighbors, edge_features, window.selected,
                                     4 * native_indices + window.slot, window.blend,
                                     np.full(n, weight / n, dtype=np.float32)), strict=True):
            dst.append(src)
        offset += n
    index_fields = (0, 1, 2, 3, 6)
    return PackedWindows(*(torch.from_numpy(np.concatenate(parts)).to(
        device=device, dtype=torch.long if i in index_fields else None) for i, parts in enumerate(fields)))


class IntegralLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.kernel = nn.Sequential(nn.Linear(5, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 1))
        self.local = nn.Linear(WIDTH, WIDTH)
        self.integral = nn.Linear(WIDTH, WIDTH, bias=False)

    def compute_weights(self, features, active_edges):
        scale = SPACING ** 2
        weights = torch.where(active_edges, scale * F.softplus(self.kernel(features)[..., 0]), 0.)
        return weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)

    def forward(self, features, neighbors, weights):
        mean = (features[:, neighbors] * weights[None, ..., None]).sum(dim=2)
        return features + F.silu(self.local(features) + self.integral(mean))


class GraphFlowEndpoint(JointFlowMatching):
    """Predict individual power residuals by a graph flow and SIA by a physical point head."""

    uses_preoperative_mask = True
    uses_graph_flow_endpoint = True

    def __init__(self, args, stats):
        super().__init__(None, None, stats['sia']['mean'], stats['sia']['std'],
                         sample_steps=FLOW_STEPS, lambda_sia=args.lambda_sia)
        self.graph_kind = args.graph_flow_endpoint
        if self.graph_kind not in ARMS:
            raise ValueError('Expected a geodesic or flat graph')
        self.image_scale = float(stats['image']['scale'])
        mean_change = torch.as_tensor(stats['image']['mean_change'], dtype=torch.float32)
        if (not math.isfinite(self.image_scale) or self.image_scale <= 0
                or mean_change.shape != (SIDE, SIDE) or not torch.isfinite(mean_change).all()):
            raise ValueError('Expected a positive image scale and a finite native fold mean change')
        self.register_buffer('mean_change', mean_change, persistent=False)
        self.clinical_count = len(args.conditions)
        width = args.clinical_embed_dim
        self.clinical = ClinicalConditionEncoder(self.clinical_count, width).global_encoder
        self.film = ClinicalFusion(WIDTH, width, 'film')
        self.point_lift = nn.Linear(4, WIDTH)
        self.point_features = nn.Sequential(nn.SiLU(), nn.Linear(WIDTH, WIDTH), nn.SiLU())
        self.local_lift = nn.Linear(WIDTH, WIDTH)
        self.global_lift = nn.Linear(5 * WIDTH + width, WIDTH)
        self.sia_head = nn.Linear(5 * WIDTH + width, 2)
        self.state_lift = nn.Linear(1, WIDTH)
        self.time_lift = nn.Linear(1, WIDTH)
        self.layers = nn.ModuleList((IntegralLayer(), IntegralLayer()))
        self.velocity_head = nn.Linear(WIDTH, 1)
        for head in (self.sia_head, self.velocity_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        x, y = (torch.from_numpy(v).float().flatten() / 4. for v in device_coordinates((SIDE, SIDE)))
        self.register_buffer('position', torch.stack((x, y), dim=-1), persistent=False)
        self.register_buffer('moments', torch.stack((torch.ones_like(x), x, y, x*x - y*y, 2*x*y), dim=-1),
                             persistent=False)
        line = torch.arange(SIDE, dtype=torch.float64) * SPACING
        cov = torch.exp(-.5 * ((line[:, None] - line[None]) / .20).square())
        self.register_buffer('rbf_factor', torch.linalg.cholesky(cov).float(), persistent=False)

    def evaluation_source(self, labels, seed, sample_index):
        """One raw per-label CPU source, with independent channels for the RBF and white terms."""
        white = fixed_sia_noise(labels, seed, sample_index, 2 * PIXELS)
        return white.reshape(len(white), 2, SIDE, SIDE)

    def native_source(self, white):
        """Separable native RBF with a 1% independent variance contribution."""
        factor = self.rbf_factor.to(white)
        smooth = factor @ white[..., 0, :, :] @ factor.transpose(0, 1)
        return .5 * (math.sqrt(.99) * smooth + .1 * white[..., 1, :, :])

    def prepare(self, pre, clinical, pre_mask):
        if (pre.ndim != 4 or pre.shape[1:] != (1, SIDE, SIDE) or not len(pre)
                or pre_mask is None or pre_mask.shape != pre.shape or clinical is None
                or clinical.shape != (len(pre), self.clinical_count)):
            raise ValueError('Expected native FRONT, a preoperative mask and matching preoperative fields')
        # Only one host transfer for the batch. There are no device operations inside geometry loops.
        masks = pre_mask.detach().to(device='cpu', dtype=torch.bool).numpy()[:, 0]
        eyes = tuple(eye_support(mask.tobytes()) for mask in masks)
        counts = [len(eye.native_pixels) for eye in eyes]
        if not all(counts):
            raise ValueError('A preoperative FRONT mask has no observed node')
        bases = np.cumsum([0, *counts]).tolist()
        lookups = []
        for eye in eyes:
            index = np.full(PIXELS, -1, dtype=np.int32)
            index[eye.native_pixels] = np.arange(len(eye.native_pixels), dtype=np.int32)
            lookups.append(index)
        native = torch.from_numpy(np.concatenate([eye.native_pixels + k * PIXELS
                                                  for k, eye in enumerate(eyes)])).to(pre.device)
        positions = native.remainder(PIXELS)
        owners = native // PIXELS
        distance = torch.from_numpy(np.concatenate([eye.distance[eye.native_pixels] for eye in eyes])).to(pre)
        inputs = torch.cat((pre.reshape(-1)[native, None], self.position[positions].to(pre),
                            distance[:, None] / RADIUS), dim=-1)
        clinical_features = self.clinical(clinical)
        gamma, beta = self.film.affine(clinical_features).chunk(2, dim=-1)
        points = self.point_features(self.point_lift(inputs) * (1 + gamma[owners]) + beta[owners])
        moments = self.moments[positions].to(points)
        summaries = []
        for lo, hi in zip(bases[:-1], bases[1:], strict=True):
            weight = moments[lo:hi]
            weight = weight / weight.abs().sum(dim=0, keepdim=True).clamp_min(1e-8)
            summaries.append((weight.transpose(0, 1) @ points[lo:hi]).flatten())
        global_features = torch.cat((torch.stack(summaries), clinical_features), dim=-1)
        return PreparedEyes(eyes, tuple(bases[:-1]), tuple(lookups), self.local_lift(points),
                            self.global_lift(global_features), self.sia_head(global_features))

    def _packs(self, context, window_ids, device, *, training=False):
        active_eyes = sum(bool(ids) for ids in window_ids)
        items, count = [], 0
        for k, (eye, ids) in enumerate(zip(context.eyes, window_ids, strict=True)):
            for window_id in ids:
                window = window_topology(eye.mask, window_id, self.graph_kind)
                n = len(window.pixels)
                if items and count + n > MAX_BATCH_NODES:
                    yield _pack(items, context, device)
                    items, count = [], 0
                items.append((k, window, 1. / (active_eyes * len(ids)) if training else 0.))
                count += n
        if items:
            yield _pack(items, context, device)

    def _static_velocity(self, pack, context):
        state_independent = context.local_features[pack.points] + context.global_features[pack.eyes]
        kernels = tuple(layer.compute_weights(pack.edge_features.to(state_independent), pack.active_edges)
                        for layer in self.layers)
        return state_independent, kernels

    def _velocity(self, state, time, pack, static):
        conditioned, kernels = static
        values = F.silu(self.state_lift(state[..., None]) + self.time_lift(time[..., None]) + conditioned)
        for layer, weights in zip(self.layers, kernels, strict=True):
            values = layer(values, pack.neighbors, weights)
        return self.velocity_head(values)[..., 0]

    def forward(self, pre, post, sia_vector=None, clinical=None, mask=None, t=None, noise=None,
                sia_magnitude=None, pre_mask=None):
        if (post.shape != pre.shape or mask is None or mask.shape != pre.shape or sia_vector is None
                or sia_vector.shape != (len(pre), 2) or not torch.isfinite(sia_vector).all()):
            raise ValueError('Expected paired images, a common mask and finite physical SIA vectors')
        context = self.prepare(pre, clinical, pre_mask)
        observed = mask.detach().to(device='cpu', dtype=torch.bool).numpy()[:, 0]
        chosen = []
        for eye, common in zip(context.eyes, observed, strict=True):
            complete = complete_window_ids(eye.mask, common)
            sampled = torch.randperm(len(complete), device='cpu')[:DRAW].tolist()
            chosen.append(tuple(complete[j] for j in sampled))
        loss_sia = F.mse_loss(context.q, sia_vector.to(context.q))
        loss_image = context.q.new_zeros(())
        if any(chosen):
            raw_shape = (len(pre), 2, SIDE, SIDE)
            raw = torch.randn(raw_shape, device=pre.device, dtype=pre.dtype) if noise is None else noise.to(pre)
            time = torch.rand(len(pre), device=pre.device, dtype=pre.dtype) if t is None else t.to(pre)
            if raw.shape != raw_shape or time.shape != (len(pre),):
                raise ValueError('Expected one native two-channel raw source and one time per eye')
            source = self.native_source(raw).reshape(-1)
            baseline = self.mean_change.reshape(-1).to(pre)
            for pack in self._packs(context, chosen, pre.device, training=True):
                indices = pack.pixels
                # Only observe the target at fully supervised nodes; discarded slots never form a bridge.
                target = (post.reshape(-1)[indices] - pre.reshape(-1)[indices]
                          - baseline[indices.remainder(PIXELS)]) * self.image_scale
                src = source[indices]
                tau = time[pack.eyes]
                state = (1 - tau) * src + tau * target
                velocity = self._velocity(state[None], tau[None], pack, self._static_velocity(pack, context))[0]
                loss_image = loss_image + ((velocity - (target - src)).square() * pack.loss_weight).sum()
        return dict(loss=loss_image + self.lambda_sia * loss_sia, loss_image=loss_image, loss_sia=loss_sia)

    @torch.no_grad()
    def sample_many(self, pre, clinical, pre_mask, noise_sources):
        """Integrate several raw sources, sharing native geometry and each static graph kernel."""
        raws = tuple(noise_sources)
        raw_shape = (len(pre), 2, SIDE, SIDE)
        if not 1 <= len(raws) <= EVAL_SOURCES or any(source.shape != raw_shape for source in raws):
            raise ValueError('Expected one to four per-eye native two-channel raw sources')
        context = self.prepare(pre, clinical, pre_mask)
        source = self.native_source(torch.stack(raws).to(pre)).flatten(1)
        parts = pre.new_zeros(len(raws), len(pre) * PIXELS * 4)
        all_windows = tuple(eye.windows for eye in context.eyes)
        times = torch.arange(FLOW_STEPS, device=pre.device, dtype=pre.dtype)[:, None, None] / FLOW_STEPS
        for pack in self._packs(context, all_windows, pre.device):
            state = source[:, pack.pixels]
            static = self._static_velocity(pack, context)
            for tau in times:
                state = state + self._velocity(state, tau, pack, static) / FLOW_STEPS
            # Four fixed window slots are unique per native pixel, so assembly needs no atomic sum.
            parts.index_copy_(1, pack.slots, state * pack.blend)
        residual = parts.reshape(len(raws), *pre.shape, 4).sum(-1) / self.image_scale
        image = torch.where(pre_mask.bool(), pre + self.mean_change + residual, 0.)
        magnitude = context.q.norm(dim=-1)
        return [dict(pred=prediction, sia_vector=context.q, sia=magnitude) for prediction in image]

    @torch.no_grad()
    def sample(self, pre, clinical=None, noise=None, steps=None, method=None, pre_mask=None):
        if noise is None or steps not in (None, FLOW_STEPS) or method not in (None, 'euler'):
            raise ValueError('Graph flow sampling requires a supplied raw source and sixteen Euler steps')
        return self.sample_many(pre, clinical, pre_mask, (noise,))[0]
