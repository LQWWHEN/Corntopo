"""Audit complete-window support and matched graph distances on frozen training masks."""

import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


SIDE, WINDOW, STRIDE, DEGREE, DRAW = 128, 12, 6, 16, 8
SPACING, RADIUS = .1, .4
REGIONS = ('all', 'boundary', 'interior')
EDGE_FIELDS = ('node_occurrences', 'changed_node_occurrences', 'directed_edges',
               'replaced_directed_edges', 'shared_edges_with_changed_distance')
PIXEL_FIELDS = ('preoperative_eyes', 'common_eyes', 'complete_window_opportunities',
                'common_eyes_with_complete_window', 'common_eyes_with_complete_changed_graph',
                'summed_training_draw_inclusion_probability')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_mask(path):
    array = np.load(path, mmap_mode='r', allow_pickle=False)
    if array.ndim != 2 or min(array.shape) < SIDE:
        raise ValueError('Unexpected FRONT array shape')
    row, column = ((length - SIDE) // 2 for length in array.shape)
    return np.isfinite(array[row:row + SIDE, column:column + SIDE].astype(np.float32))


def windows():
    starts = range(-STRIDE, SIDE, STRIDE)
    axes = [slice(max(0, lo), min(SIDE, lo + WINDOW)) for lo in starts]
    return [(row, column) for row in axes for column in axes]


WINDOWS = windows()


@lru_cache(maxsize=None)
def mesh(shape):
    h, w = shape
    pos = np.indices(shape).reshape(2, -1).T
    x, y = pos.T
    dx, dy = np.abs(x[:, None] - x[None]), np.abs(y[:, None] - y[None])
    flat = SPACING * (np.maximum(dx, dy) + (math.sqrt(2) - 1.) * np.minimum(dx, dy))
    np.fill_diagonal(flat, np.inf)
    source, dest, flank_a, flank_b, length = [], [], [], [], []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        nr, nc = x + dr, y + dc
        ok = (nr >= 0) & (nr < h) & (nc >= 0) & (nc < w)
        source.extend((x[ok] * w + y[ok]).tolist())
        dest.extend((nr[ok] * w + nc[ok]).tolist())
        flank_a.extend((nr[ok] * w + y[ok]).tolist())
        flank_b.extend((x[ok] * w + nc[ok]).tolist())
        length.extend([SPACING * math.hypot(dr, dc)] * int(ok.sum()))
    return flat, tuple(map(np.asarray, (source, dest, flank_a, flank_b, length)))


@lru_cache(maxsize=None)
def full_degrees(shape):
    return np.minimum((mesh(shape)[0] <= RADIUS + 1e-12).sum(1), DEGREE).reshape(shape)


@lru_cache(maxsize=16384)
def graph_changes(shape, key):
    """Return exact equal-degree directed change counts, aligned to visible points."""
    valid = np.frombuffer(key, dtype=np.bool_)
    nodes = np.flatnonzero(valid)
    if valid.all():
        stats = np.zeros((*shape, 3), dtype=np.uint8)
        stats[..., 0] = full_degrees(shape)
        return stats
    flat, (src, dst, a, b, length) = mesh(shape)
    good = valid[src] & valid[dst] & valid[a] & valid[b]
    graph = csr_matrix((length[good], (src[good], dst[good])), shape=(len(valid), len(valid)))
    geo = dijkstra(graph, indices=nodes, directed=True, limit=RADIUS + 1e-12)[:, nodes]
    flat = flat[np.ix_(nodes, nodes)]
    np.fill_diagonal(geo, np.inf)
    geo_order = np.argsort(np.round(geo, 10), axis=1, kind='stable')[:, :DEGREE]
    flat_order = np.argsort(np.round(flat, 10), axis=1, kind='stable')[:, :DEGREE]
    deg = np.minimum(np.isfinite(geo).sum(1), DEGREE)
    selected = np.arange(geo_order.shape[1])[None, :] < deg[:, None]
    shared = ((geo_order[:, :, None] == flat_order[:, None, :]) & selected[:, None, :]).any(axis=2) & selected
    rows = np.arange(len(nodes))[:, None]
    if np.any(selected & (flat[rows, flat_order] > RADIUS + 1e-12)):
        raise ValueError('The flat control does not have the candidate degree within the radius')
    near = np.where(selected, geo[rows, geo_order], 0.)
    flat_near = np.where(selected, flat[rows, geo_order], 0.)
    changed_rho = shared & (np.abs(near - flat_near) > 1e-10)
    stats = np.zeros((len(valid), 3), dtype=np.uint8)
    stats[nodes] = np.stack((deg, deg - shared.sum(1), changed_rho.sum(1)), axis=1)
    return stats.reshape(*shape, 3)


def window_graph(valid):
    # Distances on the full rectangular control are unchanged by cropping its endpoint bounding box.
    row, col = np.nonzero(valid)
    sl = (slice(row.min(), row.max() + 1), slice(col.min(), col.max() + 1))
    enclosed = valid[sl]
    return sl, graph_changes(enclosed.shape, enclosed.tobytes())


def draw_probability(eligible, chances):
    draw = min(DRAW, eligible)
    all_choices = math.comb(eligible, draw)
    return np.array([1 - (math.comb(eligible - n, draw) / all_choices if 0 <= n <= eligible else 0.)
                     for n in range(5)])[chances]


def eye_inventory(pre, post):
    common = pre & post
    boundary = pre & (distance_transform_edt(np.pad(pre, 1, constant_values=False))[1:-1, 1:-1]
                      <= RADIUS / SPACING + 1e-12)
    chances = np.zeros(pre.shape, dtype=np.uint8)
    changed_eligible = np.zeros(pre.shape, dtype=bool)
    window_count = np.zeros((3, 2), dtype=np.int64)
    graph_count = np.zeros((2, 3, len(EDGE_FIELDS)), dtype=np.int64)
    for window in WINDOWS:
        visible = pre[window]
        if not visible.any():
            continue
        whole = not np.any(visible & ~common[window])
        if whole:
            chances[window] += visible
        win_boundary = boundary[window]
        window_count[[0, 1 if win_boundary.any() else 2]] += (1, int(whole))
        sl, graph = window_graph(visible)
        valid = visible[sl]
        boundary_nodes = win_boundary[sl]
        changed = (graph[..., 1:] > 0).any(axis=-1)
        if whole:
            changed_eligible[window][sl] |= changed
        for region, selected in enumerate((valid, boundary_nodes, valid & ~boundary_nodes)):
            edges = graph[selected].sum(axis=0, dtype=np.int64)
            counts = (selected.sum(), (selected & changed).sum(), *edges)
            graph_count[0, region] += counts
            if whole:
                graph_count[1, region] += counts

    covered = chances > 0
    if (chances > 4).any() or (covered & ~common).any() or (changed_eligible & ~covered).any():
        raise ValueError('Window opportunity or geometry coverage violated the support')
    draw_prob = draw_probability(int(window_count[0, 1]), chances)
    if not np.isfinite(draw_prob).all() or (draw_prob[~common] != 0).any():
        raise ValueError('A missing pixel received a training draw probability')
    pixel_counts = (np.stack((pre, common, chances, covered, changed_eligible)), draw_prob.astype(np.float32))
    support = []
    for region in (pre, boundary, pre & ~boundary):
        common_region = region & common
        support.append((
            np.count_nonzero(region), np.count_nonzero(common_region), np.count_nonzero(region & covered),
            np.count_nonzero(region & changed_eligible), draw_prob[region].sum(),
            np.bincount(chances[common_region], minlength=5),
        ))
    return window_count, graph_count, pixel_counts, support


def fraction(a, b):
    return float(a / b) if b else None


def quantiles(values):
    return dict(zip(('p05', 'median', 'p95'), np.quantile(values, [.05, .50, .95]).tolist())) if values else None


def summarize(fold, items):
    windows_out, graph_out, coordinates, support = {}, {}, {}, {}
    win = np.stack([item[0] for item in items])
    graph = np.sum([item[1] for item in items], dtype=np.int64, axis=0)
    region_rows = list(zip(*(item[3] for item in items), strict=True))
    for j, region in enumerate(REGIONS):
        present, complete = win[:, j, :].sum(axis=0)
        windows_out[region] = dict(nonempty=int(present), complete=int(complete),
            complete_fraction=fraction(complete, present),
            per_eye_complete_fraction_quantiles=quantiles([good / count for count, good in win[:, j] if count]))
        graph_out[region] = {
            phase: dict(zip(EDGE_FIELDS, graph[k, j].tolist(), strict=True))
            for k, phase in enumerate(('preoperative_windows', 'complete_training_windows'))
        }
        cols = list(zip(*region_rows[j], strict=True))
        pre, common, covered, changed = [sum(col) for col in cols[:4]]
        support[region] = dict(preoperative_pixels=int(pre), common_pixels=int(common), covered_common_pixels=int(covered),
            complete_window_union_fraction=fraction(covered, common),
            changed_graph_pixels_among_covered=int(changed), changed_graph_fraction_among_covered=fraction(changed, covered),
            complete_window_opportunity_histogram_common=np.sum(cols[-1], axis=0).tolist(),
            average_probability_in_eight_window_draw_given_common=fraction(sum(cols[4]), common),
            per_eye_complete_window_union_quantiles=quantiles(
                [row[2] / row[1] for row in region_rows[j] if row[1]]))
    integer_maps = sum((item[2][0] for item in items), np.zeros((5, SIDE, SIDE), dtype=np.uint16))
    for name, grid in zip(PIXEL_FIELDS[:5], integer_maps, strict=True):
        coordinates[name] = grid.tolist()
    expected = sum((item[2][1] for item in items), np.zeros((SIDE, SIDE), dtype=np.float64))
    coordinates[PIXEL_FIELDS[5]] = np.round(expected, 7).tolist()
    reaches_gate = dict(
        all_coverage=(support['all']['complete_window_union_fraction'] or 0.) >= .8,
        boundary_coverage=(support['boundary']['complete_window_union_fraction'] or 0.) >= .5,
        boundary_geometry_change=(support['boundary']['changed_graph_fraction_among_covered'] or 0.) >= .05,
    )
    return dict(fold=fold, train_eyes=len(items), windows=windows_out, directed_graph=graph_out,
                raw_pixel_support=support, native_coordinates_aggregate=coordinates,
                decision_checks=reaches_gate)


def self_check():
    overlap = np.zeros((SIDE, SIDE), dtype=np.uint8)
    for window in WINDOWS:
        overlap[window] += 1
    assert (overlap == 4).all()
    rect = np.ones((4, 5), dtype=bool)
    assert np.all(graph_changes(rect.shape, rect.tobytes())[..., 1:] == 0)
    diagonal = np.eye(2, dtype=bool)
    assert np.all(graph_changes(diagonal.shape, diagonal.tobytes())[..., 0] == 0)
    hole = np.zeros((6, 5), dtype=bool)
    hole[2:5, 1] = hole[2:5, 3] = hole[4, 2] = True
    edges = graph_changes(hole.shape, hole.tobytes())
    assert np.any(edges[..., 1] > 0) and np.any(edges[..., 2] > 0)
    assert np.isclose(draw_probability(12, np.array([0, 1, 2]))[1], 8 / 12)
    return dict(windows=len(WINDOWS), geometric_chances_per_pixel=4, geometry_checks='PASS')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--split-file', type=Path, required=True)
    parser.add_argument('--expected-split-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    split = args.split_file
    split_hash = sha256(split)
    if split_hash != args.expected_split_sha256:
        raise ValueError('Expected the frozen patient split')
    folds = json.loads(split.read_bytes())['folds'][:3]
    if [fold['fold'] for fold in folds] != [1, 2, 3] or not all(
            len(fold['train']) == len(set(fold['train'])) > 0 for fold in folds):
        raise ValueError('Expected the first three nonempty frozen training partitions')
    root = args.data_root / 'raw' / 'FRONT'

    @lru_cache(maxsize=None)
    def inventory(label):
        try:
            pre, post = [raw_mask(root / f'{label}_{phase}.npy') for phase in ('pre', 'post')]
        except Exception:
            raise ValueError('A frozen training mask could not be recovered') from None
        return eye_inventory(pre, post)

    check = self_check()
    results = [summarize(fold['fold'], [inventory(label) for label in fold['train']]) for fold in folds]
    receipt = dict(status='PASS', phase='training_masks_only', split_sha256=split_hash,
        audit_source_sha256=sha256(Path(__file__)), unique_training_eyes=inventory.cache_info().currsize,
        invalid_zero=False, read_heldout_outcomes=False, used_postoperative_values=False,
        grid=[SIDE, SIDE], window_side=WINDOW, stride=STRIDE, first_window_start=-STRIDE,
        boundary_mm=RADIUS, graph_radius_mm=RADIUS, maximum_degree=DEGREE, windows_draw=DRAW,
        self_check=check, folds=results,
        qualifies_for_queue=all(all(fold['decision_checks'].values()) for fold in results),
        elapsed_seconds=time.perf_counter() - start)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(receipt, stream, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        stream.write('\n')
    print(json.dumps({key: value for key, value in receipt.items() if key != 'folds'}))


if __name__ == '__main__':
    main()
