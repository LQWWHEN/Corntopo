"""Single-thread CPU synthetic autograd audit. This script does not fit a model."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import scipy
import torch
from torch import nn

import reference_operator as reference
from torch_endpoint import (
    CORE_SOURCE, _transport, bounded_velocity, predict_endpoint, prepare_geometry, project_endpoint_source,
    sample_bilinear,
)


def max_error(actual, expected):
    return float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))


def check_knots():
    row, column = np.indices((5, 5))
    field = torch.from_numpy((row ** 2 + 3 * column ** 2).astype(np.float64))[None, ..., None]
    valid = torch.ones((1, 5, 5), dtype=torch.bool)
    rc = torch.tensor([[[[2., 2.], [0., 2.], [2., 2.3], [2.2, 2.]], [[5., 0.], [4., 4.],
                        [2.2, 2.3], [2., 0.]]]], dtype=torch.float64, requires_grad=True)
    sampled, reliable = sample_bilinear(field, valid, rc)
    jac = torch.autograd.grad(sampled.sum(), rc)[0]
    expected = torch.tensor([[[[4., 12.], [1., 12.], [4., 15.], [5., 12.]], [[0., 0.], [7., 21.],
                              [5., 15.], [4., 3.]]]], dtype=field.dtype)
    torch.testing.assert_close(jac, expected, rtol=0., atol=1e-13)
    assert reliable.tolist() == [[[True, True, True, True], [False, True, True, True]]]

    valid[0, 2, 3] = False
    field[0, 2, 3, 0] = float('nan')
    rc = torch.tensor([[[[2., 2.], [2., 2.3]]]], dtype=torch.float64, requires_grad=True)
    sampled, reliable = sample_bilinear(field, valid, rc)
    jac = torch.autograd.grad(sampled.sum(), rc)[0]
    assert reliable.tolist() == [[[True, False]]]
    assert jac.tolist() == [[[[4., 9.], [0., 0.]]]]
    return {'center_gradient_rc': [4., 12.], 'edge_gradient_rc': [1., 12.],
            'mixed_integer_row_gradient_rc': [4., 15.], 'mixed_integer_column_gradient_rc': [5., 12.],
            'masked_neighbor_one_sided_gradient_rc': [4., 9.], 'invalid_footprint_gradient_rc': [0., 0.]}


def synthetic_grid(shape=(128, 128), vertex=(64., 64.)):
    x, y = reference.device_coordinates(shape, vertex_rc=vertex)
    radius_mm = .045 * min(shape)
    disk = x*x + y*y < radius_mm ** 2
    first_mask = disk & ((x - .40 * radius_mm) ** 2 + (y + .20 * radius_mm) ** 2 > .32 ** 2)
    second_mask = disk & ((x + .50 * radius_mm) ** 2 + (y - .30 * radius_mm) ** 2 > .27 ** 2)
    asym = 42. + .6 * x*x + .35 * y*y + .2 * x*y + .01 * x**3 + .015 * x*y*y
    masks = np.stack((first_mask, second_mask))
    pre = np.where(masks, np.stack((asym, np.full_like(asym, 42.))), np.nan)
    source = np.where(masks, np.stack((.8 + .2 * x + .3 * y, np.full_like(asym, 1.25))), np.nan)
    baseline = .60 + .10 * x
    return x, y, masks, pre, source, baseline


def check_reference():
    x, y, masks, pre, source, baseline = synthetic_grid()
    valid, pre_D, source_D, mean_change_D = map(torch.from_numpy, (masks, pre, source, baseline))
    geometry = prepare_geometry(pre_D, valid)
    coefficients = np.array([[.6, -.5, .29, -.2, .13, .05], [.075, -.06, .03, -.02, .01, .003]])
    coeff = torch.from_numpy(coefficients)
    zeros = torch.zeros_like(source_D)
    identity = predict_endpoint(geometry, torch.zeros_like(coeff), zeros, torch.zeros_like(mean_change_D))
    assert torch.equal(identity.power_D, geometry.pre_D)
    assert torch.equal(identity.reliable_path, valid)
    assert geometry.source_rank.tolist() == [6, 0]

    result = {}
    constant_error = None
    for method in ('transport', 'linear', 'additive'):
        out = predict_endpoint(geometry, coeff, source_D, mean_change_D, method=method)
        assert torch.equal(out.valid, valid) and out.power_D.shape == valid.shape
        assert bool((out.power_D[~valid] == 0.).all())
        errors = {key: [] for key in ('power_D', 'geometric_change_D', 'source_change_D', 'raw_source_change_D',
                                      'departure_rc', 'tangent_inner_product')}
        for b, (p, mask, s, c) in enumerate(zip(pre, masks, source, coefficients)):
            modes = reference.stationary_velocity_modes(mask)
            velocity = reference.bounded_velocity(c, modes)
            departure = reference.index_grid(mask.shape)
            reliable = mask
            if method == 'transport':
                endpoint = reference.integrate_endpoint(p, mask, velocity, s)
                change, raw = endpoint.advected_change_D, endpoint.source_change_D
                departure, reliable = endpoint.departure_rc, endpoint.reliable_path
            elif method == 'linear':
                change, raw = reference.linear_endpoint(p, mask, velocity, s)
            else:
                u, v = x / 4., y / 4.
                beta = np.stack((np.ones_like(u), u, v, u*u + v*v, u*u - v*v, 2*u*v))
                change, raw = np.einsum('k,khw->hw', c, beta) * modes[0, ..., 0], np.where(mask, s, 0.)
            image, projected, rank = reference.gauged_prediction(p, mask, baseline, change, raw, modes)
            assert rank == geometry.source_rank[b].item()
            assert np.array_equal(out.reliable_path[b].numpy(), reliable)
            templates, complete = reference.tangent_modes(p, mask, modes)
            for key, expected in (('power_D', image), ('geometric_change_D', change),
                                  ('source_change_D', projected), ('raw_source_change_D', raw),
                                  ('departure_rc', departure)):
                errors[key].append(max_error(getattr(out, key)[b].numpy(), expected))
            errors['tangent_inner_product'].append(
                float(np.max(np.abs(templates[:, complete] @ out.source_change_D[b].numpy()[complete]))))
            if b == 1 and method == 'transport':
                constant_error = max_error(out.power_D[b][valid[b]], (43.25 + mean_change_D)[valid[b]])
                assert constant_error < 1e-12
        result[method] = {key: max(values) for key, values in errors.items()}
        assert max(v for k, v in result[method].items() if k != 'tangent_inner_product') < 1e-11
        assert result[method]['tangent_inner_product'] < 1e-8

    velocity = torch.tensor((.20, .10), dtype=pre_D.dtype).expand(*pre_D.shape, 2)
    departure, change, raw, reliable = _transport(geometry, velocity, torch.where(valid, source_D, 0.), steps=8)
    for b in range(2):
        compare = reference.integrate_endpoint(pre[b], masks[b], velocity[b].numpy(), source[b])
        assert np.array_equal(reliable[b], compare.reliable_path)
        for actual, expected in ((departure[b], compare.departure_rc), (change[b], compare.advected_change_D),
                                 (raw[b], compare.source_change_D)):
            assert max_error(actual, expected) < 1e-12
    fallback = valid & ~reliable
    assert bool(fallback.any()) and bool((change[fallback] == 0.).all())
    assert torch.equal(raw[fallback], source_D[fallback])
    assert torch.equal(departure[fallback], geometry.origin_rc[fallback])
    return {'shape': list(pre_D.shape), 'observed_pixel_count': valid.sum(dim=(1, 2)).tolist(),
            'rank': geometry.source_rank.tolist(), 'identity_max_error_D': 0.,
            'constant_with_source_max_error_D': constant_error,
            'unbounded_translation_fallback_pixels': fallback.sum(dim=(1, 2)).tolist(),
            'max_numpy_differences_by_arm': result}


def check_directional():
    shape, vertex = (48, 48), (24., 24.)
    x, y, masks, pre, sources, baseline = synthetic_grid(shape, vertex)
    valid = torch.from_numpy(masks[:1])
    pre_D, source_D, mean_change_D = map(torch.from_numpy, (pre[:1], sources[:1], baseline))
    geometry = prepare_geometry(pre_D, valid, vertex_rc=vertex)
    test = np.where(masks[0], .8 * x + .4 * y + np.sin(.82 * x + .27 * y) + .12 * x*y, 0.)
    probe = torch.from_numpy(test)[None] / np.count_nonzero(test)
    zeros = torch.zeros_like(source_D)
    zero_coeff = torch.zeros((1, 6), dtype=pre_D.dtype, requires_grad=True)
    endpoint = predict_endpoint(geometry, zero_coeff, zeros, mean_change_D)
    actual = torch.autograd.grad((probe * endpoint.power_D).sum(), zero_coeff)[0]
    modes = reference.stationary_velocity_modes(masks[0], vertex_rc=vertex)
    tangent, _ = reference.tangent_modes(pre[0], masks[0], modes)
    expected = np.einsum('khw,hw->k', tangent, probe.numpy()[0])
    error = max_error(actual.numpy()[0], expected)
    assert np.min(np.abs(expected)) > 1e-4 and error < 1e-12

    geometry32 = prepare_geometry(pre_D.float(), valid, vertex_rc=vertex)
    zero32 = torch.zeros((1, 6), dtype=torch.float32, requires_grad=True)
    endpoint32 = predict_endpoint(geometry32, zero32, zeros.float(), mean_change_D.float())
    actual32 = torch.autograd.grad((probe.float() * endpoint32.power_D).sum(), zero32)[0]
    error32 = max_error(actual32.numpy()[0], expected)
    assert bool((actual32 != 0).all()) and error32 < 3e-6

    c = torch.tensor([[.074, -.061, .008, .006, -.005, .003]], dtype=pre_D.dtype, requires_grad=True)
    direction = torch.tensor([[.22, -.13, .26, .21, -.29, .13]], dtype=pre_D.dtype)
    source_D = torch.where(valid, source_D, 0.).requires_grad_()
    source_delta = torch.from_numpy(np.cos(x - .5*y) + .1*x*y)[None]
    # The interior probe stays away from both the disk taper and the hole taper.
    interior = (x >= -.70) & (x <= -.15) & (y >= .15) & (y <= .65)
    core = torch.from_numpy(interior & masks[0])[None]
    interior_probe = probe * core
    endpoint = predict_endpoint(geometry, c, source_D, mean_change_D)
    assert bool((endpoint.departure_rc[core] - endpoint.departure_rc[core].round()).abs().min() > .01)
    assert bool(endpoint.reliable_path[core].all())
    assert float(torch.linalg.vector_norm(bounded_velocity(c.detach(), geometry.velocity_modes), dim=-1).max()) < .30
    grad_c, grad_s = torch.autograd.grad((interior_probe * endpoint.power_D).sum(), (c, source_D))
    auto_c = float((grad_c * direction).sum())
    auto_s = float((grad_s * source_delta).sum())

    @torch.no_grad()
    def objective(coefficients, source):
        return float((interior_probe * predict_endpoint(geometry, coefficients, source, mean_change_D).power_D).sum())

    h = 1e-5
    fd_c = (objective(c + h * direction, source_D) - objective(c - h * direction, source_D)) / (2*h)
    fd_s = (objective(c, source_D + h * source_delta) - objective(c, source_D - h * source_delta)) / (2*h)
    assert min(abs(auto_c), abs(auto_s)) > 1e-5
    assert max(abs(auto_c - fd_c), abs(auto_s - fd_s)) < 1e-8
    projected = endpoint.source_change_D.detach().numpy()[0]
    source_inner_product = float(np.max(np.abs(tangent.reshape(6, -1) @ projected.ravel())))
    raw_endpoint_source = endpoint.raw_source_change_D.detach().requires_grad_()
    projected_source = project_endpoint_source(raw_endpoint_source, geometry)
    projector_adjoint = torch.autograd.grad((interior_probe * projected_source).sum(), raw_endpoint_source)[0]
    adjoint_inner_product = float(np.max(np.abs(tangent.reshape(6, -1) @ projector_adjoint.numpy().ravel())))
    assert max(source_inner_product, adjoint_inner_product) < 1e-8
    return {'shape': list(pre_D.shape), 'zero_coefficient_gradient_float64': actual.numpy()[0].tolist(),
            'zero_coefficient_gradient_float32': actual32.numpy()[0].tolist(),
            'zero_gradient_max_error_against_numpy_tangent': {'float64': error, 'float32': error32},
            'noninteger_coeff_direction': {'autograd': auto_c, 'centered_finite_difference': fd_c, 'h': h},
            'noninteger_source_direction': {'autograd': auto_s, 'centered_finite_difference': fd_s, 'h': h},
            'projected_endpoint_source_max_tangent_inner_product': source_inner_product,
            'source_projector_adjoint_max_tangent_inner_product': adjoint_inner_product}


class ShapeAuditHeads(nn.Module):
    """Minimal heads to count equal outputs; no encoder, optimizer, or fitting."""

    def __init__(self, width):
        super().__init__()
        self.geometry_head = nn.Linear(width, 6, dtype=torch.float64)
        self.source_head = nn.Conv2d(width, 1, 1, dtype=torch.float64)
        self.sia_head = nn.Linear(width, 2, dtype=torch.float64)

    def forward(self, features, geometry, mean_change_D, method):
        mask = geometry.valid[:, None]
        mean = (features * mask).sum(dim=(2, 3)) / mask.sum(dim=(2, 3))
        coefficients = self.geometry_head(mean)
        source = self.source_head(features)[:, 0]
        image = predict_endpoint(geometry, coefficients, source, mean_change_D, method=method)
        return image.power_D, self.sia_head(mean)


def check_heads():
    _, _, masks, pre, _, baseline = synthetic_grid((48, 48), (24., 24.))
    torch.manual_seed(420)
    geometry = prepare_geometry(torch.from_numpy(pre), torch.from_numpy(masks), vertex_rc=(24., 24.))
    features = torch.randn((2, 16, 48, 48), dtype=torch.float64)
    mean_change_D = torch.from_numpy(baseline)
    counts, shapes, q_values = {}, {}, []
    for method in ('transport', 'linear', 'additive'):
        torch.manual_seed(21)
        heads = ShapeAuditHeads(16)
        image, q = heads(features, geometry, mean_change_D, method)
        assert tuple(image.shape) == (2, 48, 48) and tuple(q.shape) == (2, 2)
        assert bool(torch.isfinite(image).all()) and bool(torch.isfinite(q).all())
        counts[method] = sum(parameter.numel() for parameter in heads.parameters())
        shapes[method] = {'image': list(image.shape), 'sia_vector': list(q.shape)}
        q_values.append(q)
    assert set(counts.values()) == {153}
    assert all(torch.equal(q, q_values[0]) for q in q_values)
    return {'head_parameters_by_arm': counts, 'arithmetic_parameters_by_arm': dict.fromkeys(counts, 0),
            'output_shapes_by_arm': shapes, 'same_sia_values': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_device('cpu')
    knots = check_knots()
    with torch.no_grad():
        forward, heads = check_reference(), check_heads()
    gradient = check_directional()
    home = Path(__file__).resolve().parent
    sources = ('reference_operator.py', 'torch_endpoint.py', 'verify_torch_endpoint.py')
    receipt = {
        'status': 'passed', 'scope': 'synthetic_only', 'cpu_threads': torch.get_num_threads(),
        'interop_threads': torch.get_num_interop_threads(), 'device': 'cpu', 'torch': torch.__version__,
        'numpy': np.__version__, 'scipy': scipy.__version__, 'steps': 8, 'elapsed_seconds': time.perf_counter() - start,
        'knot_sampling': knots, 'numpy_forward': forward, 'autograd': gradient, 'heads': heads,
        'sha256': {name: hashlib.sha256((home / name).read_bytes()).hexdigest() for name in sources},
        'runtime_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in (CORE_SOURCE, reference.GEOMETRY_SOURCE)},
    }
    args.output.write_text(json.dumps(receipt, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
