"""Check angular sign and reflection invariance on synthetic power fields only."""

import math
import torch


def check_meridians(axial, conditioned, harmonic_loss, shape):
    n = 128
    grid = (torch.arange(n, dtype=torch.float64) + .5) * 2 / n - 1
    y, x = torch.meshgrid(-grid, grid, indexing="ij")
    r2 = x.square() + y.square()
    disk = (r2 <= 1).double()
    c, s = (x.square() - y.square()) * disk, 2 * x * y * disk
    phase = math.radians(60)
    q = torch.tensor([[math.cos(phase), math.sin(phase)]], dtype=torch.float64)
    # Choose coefficients giving the specified direction even on a discrete disk.
    z = (q[0, 0] * c / c.square().sum() + q[0, 1] * s / s.square().sum())[None, None]
    lab = axial(s[None, None])
    assert lab[0, -1] > 0
    frame = conditioned(z, q)[0, -2:]
    direction = frame / frame.norm()
    expected = torch.tensor([math.cos(2 * phase), -math.sin(2 * phase)], dtype=torch.float64)
    torch.testing.assert_close(direction, expected, atol=1e-10, rtol=0)
    field = shape(q, n, n)[0, 0]
    reflected = c * q[0, 0] - s * q[0, 1]
    torch.testing.assert_close(field, reflected, atol=1e-12, rtol=0)
    # Asymmetric support ensures the reflection test exercises the masked Gram matrix.
    p = (x + .4 * s - .2 * c + y.pow(3))[None, None]
    valid = ((x + .7 * y) < .65)[None, None].double()
    a = harmonic_loss(p, torch.zeros_like(p), valid)
    b = harmonic_loss(p.flip(-2), torch.zeros_like(p), valid.flip(-2))
    torch.testing.assert_close(a, b, atol=1e-10, rtol=0)
    return dict(status='PASS', reference_axis_degrees=30., lab_sine_positive=bool(lab[0, -1] > 0),
                conditioned_unit_pair=direction.tolist(), reflected_shape_error=float((field-reflected).abs().max()),
                harmonic_energy_error=float((a-b).abs()))
