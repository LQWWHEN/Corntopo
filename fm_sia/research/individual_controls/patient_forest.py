"""Patient-split forests with one common donor measure for FRONT and polar SIA."""

from dataclasses import dataclass
import numpy as np
from sklearn.tree import DecisionTreeRegressor


@dataclass(frozen=True)
class Inputs:
    front: np.ndarray
    front_valid: np.ndarray
    clinical: np.ndarray
    auxiliary_common_pixels: None = None


def divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=np.float64), where=b > 0)


def moments(field, valid, protocol):
    """Return mask and value moments around the vertex, with Y pointing up."""
    row, col = np.indices(field.shape[1:])
    origin_row, origin_col = protocol['vertex']
    x, y = col - origin_col, origin_row - row
    rr = x * x + y * y
    theta = np.arctan2(y, x)
    basis = np.stack([np.cos(theta), np.sin(theta), np.cos(2 * theta), np.sin(2 * theta)], axis=-1)
    basis[rr == 0] = 0.
    edges = np.square(np.array(protocol['radial_edges_mm']) / protocol['grid_mm'])
    mask_terms, power_terms = [], []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        ring = (rr >= lo) & (rr < hi)
        b = basis[ring]
        observed = valid[:, ring].astype(np.float64)
        y_ring = np.where(valid[:, ring], field[:, ring], 0.).astype(np.float64)
        n = observed.sum(1, keepdims=True)
        mean = divide(y_ring.sum(1, keepdims=True), n)
        mask_terms.extend([n / len(b), (observed @ b) / len(b)])
        power_terms.extend([mean, divide((y_ring - mean * observed) @ b, n)])
    return np.hstack(mask_terms), np.hstack(power_terms)


def designs(data, protocol):
    mask, power = moments(data.front, data.front_valid, protocol)
    return {'clinical': data.clinical, 'support': np.hstack([data.clinical, mask]),
            'power': np.hstack([data.clinical, mask, power])}


def split_targets(blocks, grow):
    """Each task block has unit total variance unless it is constant."""
    values = []
    for block in blocks:
        target = block[grow].astype(np.float64)
        diff = target - target.mean(0)
        scale = np.linalg.norm(diff) / np.sqrt(len(diff))
        values.append(diff / scale if scale > 1e-12 else np.zeros_like(diff))
    return np.hstack(values)


def patient_draw(groups, rng):
    labels, index = np.unique(groups, return_inverse=True)
    order = rng.permutation(len(labels))
    left, right = np.split(order, [len(order) // 2])
    grow = np.asarray([rng.choice(np.flatnonzero(index == p)) for p in left])
    donors = np.flatnonzero(np.isin(index, right))
    return grow, donors


def donor_weights(fitted, x, donors, patients, minimum):
    """Route estimation eyes, backing up a leaf until enough patients contribute."""
    tree = fitted.tree_
    nodes = np.arange(tree.node_count)
    branch = tree.children_left >= 0
    parents = np.full(len(nodes), -1, dtype=int)
    parents[tree.children_left[branch]] = nodes[branch]
    parents[tree.children_right[branch]] = nodes[branch]
    visits = fitted.decision_path(x[donors]).toarray().astype(bool)
    leaves = nodes[~branch]
    weights = np.zeros((len(leaves), len(x)), dtype=np.float64)
    backoffs = 0
    for row, leaf in enumerate(leaves):
        node = leaf
        while True:
            eyes = donors[visits[:, node]]
            ids, inverse, count = np.unique(patients[eyes], return_inverse=True, return_counts=True)
            if len(ids) >= minimum:
                break
            node = parents[node]
            if node < 0:
                raise ValueError('Estimation half has too few patients')
        backoffs += int(leaf != node)
        weights[row, eyes] = 1. / (len(ids) * count[inverse])
    return leaves, weights, backoffs


def fit_forest(x, patients, targets, protocol, seed):
    rng = np.random.default_rng(seed)
    roots, records, tables = [], [], []
    offset, next_row, backoffs = 0, 0, 0
    for _ in range(protocol['tree_count']):
        grow, donors = patient_draw(patients, rng)
        tree = DecisionTreeRegressor(min_samples_leaf=protocol['min_leaf_patients'],
                                     random_state=int(rng.integers(2 ** 31)))
        tree.fit(x[grow], split_targets(targets, grow))
        leaves, table, moved = donor_weights(tree, x, donors, patients, protocol['min_donor_patients'])
        backoffs += moved
        # Store routing and donor weights only. CART fitted leaf means are discarded.
        t = tree.tree_
        rows = np.full(t.node_count, -1)
        rows[leaves] = next_row + np.arange(len(leaves))
        records.append(np.column_stack([t.feature, t.threshold, t.children_left + offset,
                                        t.children_right + offset, rows]))
        tables.append(table)
        roots.append(offset)
        offset += t.node_count
        next_row += len(leaves)
    return dict(roots=np.array(roots), nodes=np.vstack(records), weights=np.vstack(tables),
                backoffs=np.asarray(backoffs))


def kernel(forest, features):
    # sklearn compares a float32 feature to a float64 threshold.
    x = features.astype(np.float32).astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError('Incomplete preoperative inputs')
    nodes = forest['nodes']
    current = np.broadcast_to(forest['roots'][:, None], (len(forest['roots']), len(x))).copy()
    while True:
        trees, eyes = np.nonzero(nodes[current, 4] < 0)
        if not len(eyes):
            break
        split = nodes[current[trees, eyes]]
        left = x[eyes, split[:, 0].astype(int)] <= split[:, 1]
        current[trees, eyes] = np.where(left, split[:, 2], split[:, 3])
    rows = nodes[current, 4].astype(int)
    # Avoid a query x tree x all-eyes intermediate.
    result = np.zeros((len(x), forest['weights'].shape[1]))
    for row in rows:
        result += forest['weights'][row]
    return result / len(rows)


def weighted_median(radius, weights):
    """Average the bracketing radii if half the mass is reached exactly."""
    order = np.argsort(radius, kind='stable')
    cdf = np.cumsum(weights[:, order], axis=1)
    cdf /= cdf[:, -1:]
    lo = np.argmax(cdf >= .5 - 1e-12, axis=1)
    hi = np.argmax(cdf > .5 + 1e-12, axis=1)
    return (radius[order[lo]] + radius[order[hi]]) / 2.


def fit(train, post, post_valid, q, patients, protocol, fold):
    valid = train.front_valid & post_valid
    change = np.where(valid, post.astype(np.float64) - train.front, 0.)
    _, change_terms = moments(change, valid, protocol)
    radius = np.linalg.norm(q, axis=1)
    direction = divide(q, radius[:, None])
    direction[radius < protocol['stable_axis_D']] = 0.
    targets = (change_terms, radius[:, None], direction)
    state = dict(change=change, valid=valid, radius=radius, direction=direction,
                 reference_support=valid.any(0))
    for arm, x in designs(train, protocol).items():
        forest = fit_forest(x, np.asarray(patients), targets, protocol, protocol['seed'] + fold)
        state.update({arm + '_' + key: v for key, v in forest.items()})
    return state


def measure(state, arm, features):
    return kernel({k: state[arm + '_' + k] for k in ('roots', 'nodes', 'weights')}, features)


def equalize_effective_eyes(probabilities):
    """Mix toward uniform so all forests have the same L2 mass per query."""
    uniform = probabilities['PM']
    deviation = {k: np.linalg.norm(v - uniform, axis=1, keepdims=True)
                 for k, v in probabilities.items() if k != 'PM'}
    target = np.minimum.reduce(list(deviation.values()))
    result = {'PM': uniform}
    for name, distance in deviation.items():
        fraction = divide(target, distance)
        result[name] = (1. - fraction) * uniform + fraction * probabilities[name]
    return result


def predict(query, state, protocol, *, matched=False):
    """The held-out inputs contain only preoperative fields and masks."""
    matrices = designs(query, protocol)
    count = len(state['change'])
    probabilities = {'PM': np.full((len(query.front), count), 1. / count)}
    probabilities.update({k: measure(state, k, x) for k, x in matrices.items()})
    if matched:
        probabilities = equalize_effective_eyes(probabilities)
    valid = state['valid'].reshape(count, -1).astype(np.float64)
    values = state['change'].reshape(count, -1)
    result, audits = {}, {}
    mean = divide(values.sum(0), valid.sum(0))
    for arm in protocol['arms']:
        w = probabilities[arm]
        if np.min(w) < 0 or np.max(np.abs(w.sum(1) - 1)) > 1e-10:
            raise ArithmeticError('Donor probability mass')
        observed = w @ valid
        delta = np.where(observed > 0, divide(w @ values, observed), mean)
        image = np.where(query.front_valid, query.front + delta.reshape(query.front.shape), 0.)
        radius = weighted_median(state['radius'], w)
        unit = w @ state['direction']
        no_axis = np.linalg.norm(unit, axis=1) < 1e-12
        unit[no_axis] = state['direction'].mean(axis=0)
        q = radius[:, None] * divide(unit, np.linalg.norm(unit, axis=1, keepdims=True))
        result[arm] = (image.astype(np.float32), q)
        audits[arm] = dict(mean_effective_eyes=float(np.mean(1. / np.square(w).sum(1))),
                            reference_pixels=int(np.sum(query.front_valid & (observed.reshape(image.shape) == 0))),
                            fallback_axes=int(no_axis.sum()))
    return result, audits
