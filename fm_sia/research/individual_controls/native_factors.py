"""Cross native image moments with availability and values of PRE landmarks."""

import numpy as np

import limbal_frame as parent

Inputs = parent.Inputs
REUSE = {'PM': 'PM', 'support_measured': 'support_native', 'power_measured': 'power_native'}


def designs(data, diameter, protocol):
    """The two existing native regressions are restored from forecasts, never refit."""
    present = parent.landmarks(data.geometry)
    disk, xy = parent.sampling_grid(data.front.shape[1:], protocol)
    coverage, power = (np.stack(block) for block in zip(*(
        parent.moment_pair(xy, field, valid, protocol)
        for field, valid in zip(data.front[:, disk], data.front_valid[:, disk], strict=True)
    ), strict=True))
    measured = np.where(present[:, None], data.geometry, [0., 0., diameter])
    image_blocks = {'clinical': [], 'support': [coverage], 'power': [coverage, power]}
    metadata = {'none': [], 'available': [present], 'measured': [measured, present]}
    blocks = {}
    for arm in protocol['arms']:
        if arm in REUSE:
            continue
        image, geometry = arm.split('_')
        blocks[arm] = np.column_stack([data.clinical, *metadata[geometry], *image_blocks[image]])
    return blocks, present


def fit(train, post, post_valid, q, protocol):
    return parent.fit(train, post, post_valid, q, protocol, build_features=designs)


def predict(queries, state, protocol, archived):
    """Merge frozen same-partition forecasts in the identical row order."""
    fresh, diagnostics = parent.predict(queries, state, protocol, build_features=designs)
    for current, original in REUSE.items():
        image, vector = archived[original]
        if image.shape != queries.front.shape or vector.shape != (len(image), 2):
            raise ValueError('Saved prediction dimensions do not match')
        if current == 'PM':
            for a, b in zip(fresh[current], (image, vector), strict=True):
                np.testing.assert_array_equal(a, b)
        fresh[current] = (image, vector)
    return {name: fresh[name] for name in protocol['arms']}, diagnostics
