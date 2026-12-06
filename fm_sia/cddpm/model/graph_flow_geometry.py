"""Fixed native windows and degree-matched neighbourhoods on preoperative support."""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


SIDE, WINDOW, STRIDE, DEGREE, DRAW = 128, 12, 6, 16, 8
SPACING, RADIUS = .1, .4
ARMS = ('geodesic', 'flat')
STARTS = tuple(range(-STRIDE, SIDE, STRIDE))
ANCHORS = tuple((r, c) for r in STARTS for c in STARTS)
WINDOWS = tuple((slice(max(0, r), min(SIDE, r + WINDOW)), slice(max(0, c), min(SIDE, c + WINDOW)))
                for r, c in ANCHORS)
BOUNDS = tuple(np.array(v) for v in zip(*[(r.start, r.stop, c.start, c.stop) for r, c in WINDOWS], strict=True))


def native_boundary_distance(pre_mask):
    return SPACING * distance_transform_edt(np.pad(pre_mask, 1, constant_values=False))[1:-1, 1:-1]


def _window_counts(mask):
    integral = np.pad(mask, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    r0, r1, c0, c1 = BOUNDS
    return integral[r1, c1] - integral[r0, c1] - integral[r1, c0] + integral[r0, c0]


def complete_window_ids(pre_mask, common_mask):
    """Indices of windows with at least one preoperative node and no missing target node."""
    pre, observed = np.asarray(pre_mask, dtype=bool), np.asarray(common_mask, dtype=bool)
    if pre.shape != (SIDE, SIDE) or observed.shape != pre.shape:
        raise ValueError('Expected two single-eye native masks')
    return tuple(np.flatnonzero((_window_counts(pre) > 0) & (_window_counts(pre & ~observed) == 0)))


def visible_window_ids(pre_mask):
    return tuple(np.flatnonzero(_window_counts(pre_mask) > 0))


@lru_cache(maxsize=None)
def mesh(shape):
    h, w = shape
    x, y = np.indices(shape).reshape(2, -1)
    dx, dy = np.abs(x[:, None] - x[None]), np.abs(y[:, None] - y[None])
    flat = SPACING * (np.maximum(dx, dy) + (math.sqrt(2) - 1.) * np.minimum(dx, dy))
    np.fill_diagonal(flat, np.inf)
    edges = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        nr, nc = x + dr, y + dc
        ok = (nr >= 0) & (nr < h) & (nc >= 0) & (nc < w)
        edges.append((x[ok] * w + y[ok], nr[ok] * w + nc[ok], nr[ok] * w + y[ok],
                      x[ok] * w + nc[ok], np.full(ok.sum(), SPACING * math.hypot(dr, dc))))
    return flat, tuple(np.concatenate(items) for items in zip(*edges, strict=True))


@lru_cache(maxsize=None)
def full_degrees(shape):
    return np.minimum((mesh(shape)[0] <= RADIUS + 1e-12).sum(1), DEGREE).reshape(shape)


@dataclass(frozen=True)
class PairedNeighbors:
    valid_nodes: np.ndarray
    geodesic: np.ndarray
    flat: np.ndarray
    geodesic_distance: np.ndarray
    flat_distance: np.ndarray
    selected: np.ndarray


@lru_cache(maxsize=4096)
def paired_neighbors(shape, packed_mask):
    """Use identical visible endpoints and out-degrees for both distance rules."""
    valid = np.frombuffer(packed_mask, dtype=np.bool_)
    nodes = np.flatnonzero(valid)
    flat, (src, dst, flank_a, flank_b, length) = mesh(shape)
    if valid.all():
        geo = np.where(flat <= RADIUS + 1e-12, flat, np.inf)
    else:
        on = valid[src] & valid[dst] & valid[flank_a] & valid[flank_b]
        graph = csr_matrix((length[on], (src[on], dst[on])), shape=(len(valid), len(valid)))
        geo = dijkstra(graph, indices=nodes, directed=True, limit=RADIUS + 1e-12)[:, nodes]
        flat = flat[np.ix_(nodes, nodes)]
        np.fill_diagonal(geo, np.inf)
    geodesic = np.argsort(np.round(geo, 10), axis=1, kind='stable')[:, :DEGREE]
    flat_order = np.argsort(np.round(flat, 10), axis=1, kind='stable')[:, :DEGREE]
    degree = np.minimum(np.isfinite(geo).sum(1), DEGREE)
    selected = np.arange(geodesic.shape[1])[None, :] < degree[:, None]
    row = np.arange(len(nodes))[:, None]
    flat_distance = flat[row, flat_order]
    if np.any(selected & (flat_distance > RADIUS + 1e-12)):
        raise ValueError('The flat control lacks the geodesic degree within the radius')
    return PairedNeighbors(nodes, geodesic.astype(np.int16), flat_order.astype(np.int16),
                           np.where(selected, geo[row, geodesic], 0.),
                           np.where(selected, flat_distance, 0.), selected)


def visible_bounds(mask):
    """Crop empty margins without affecting shortest paths or native row-major ties."""
    r, c = np.nonzero(mask)
    return slice(r.min(), r.max() + 1), slice(c.min(), c.max() + 1)


def _window_blending():
    total = np.zeros((SIDE, SIDE), np.float32)
    parts = []
    for (r, c), window in zip(ANCHORS, WINDOWS, strict=True):
        sy, sx = window
        v = np.arange(sy.start, sy.stop) - r
        u = np.arange(sx.start, sx.stop) - c
        taper_v = 1 + np.minimum(v, WINDOW - 1 - v)
        taper_u = 1 + np.minimum(u, WINDOW - 1 - u)
        weight = (taper_v[:, None] * taper_u[None, :]).astype(np.float32)
        total[window] += weight
        parts.append(weight)
    return tuple(weight / total[window] for weight, window in zip(parts, WINDOWS, strict=True))


BLEND = _window_blending()
SLOTS = tuple(2 * ((r // STRIDE) % 2) + (c // STRIDE) % 2 for r, c in ANCHORS)
NATIVE_PIXELS = np.arange(SIDE * SIDE, dtype=np.int32).reshape(SIDE, SIDE)


@dataclass(frozen=True)
class WindowTopology:
    pixels: np.ndarray
    neighbors: np.ndarray
    distances: np.ndarray
    selected: np.ndarray
    blend: np.ndarray
    slot: int


def window_topology(pre_mask, window_id, arm):
    """Nodes in a native window and its static padded neighbour indices."""
    window = WINDOWS[window_id]
    visible = pre_mask[window]
    if not visible.any() or arm not in ARMS:
        raise ValueError('Expected a nonempty preoperative window and a known graph arm')
    bounds = visible_bounds(visible)
    cropped = visible[bounds]
    paired = paired_neighbors(cropped.shape, cropped.tobytes())
    nodes = paired.valid_nodes
    pixels = NATIVE_PIXELS[window][bounds].ravel()[nodes]
    blend = BLEND[window_id][bounds].ravel()[nodes]
    indices, distances = ((paired.geodesic, paired.geodesic_distance) if arm == 'geodesic'
                          else (paired.flat, paired.flat_distance))
    # Empty slots reference the existing receiver node and have zero weight.
    slots = np.broadcast_to(np.arange(len(nodes), dtype=np.int32)[:, None], (len(nodes), DEGREE)).copy()
    weights = np.zeros((len(nodes), DEGREE), dtype=np.float32)
    selected = np.zeros((len(nodes), DEGREE), dtype=bool)
    k = indices.shape[1]
    slots[:, :k] = np.where(paired.selected, indices, slots[:, :k])
    weights[:, :k] = distances
    selected[:, :k] = paired.selected
    return WindowTopology(pixels, slots, weights, selected, blend, SLOTS[window_id])
