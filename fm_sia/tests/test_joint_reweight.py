"""Independent augmented least squares, axial equivariance and the complete compiled readout."""

import numpy as np
import torch

from test_split_kernel import exercise_kernel_step
from model.split_kernel import patient_references, solve_pair


def reference(z, q):
    r = np.linalg.norm(q, axis=1)
    median = np.median(r)
    stable = r >= .1
    u = q[stable] / r[stable, None]

    def fit(x, y, w, location=None):
        w = w / w.sum()
        center = w @ x
        scale = np.sqrt(w[:, None])
        design = np.vstack([scale * (x - center), np.sqrt(.2) * np.eye(x.shape[1])])
        target = np.vstack([scale * (y - w @ y), np.zeros((x.shape[1], y.shape[1]))])
        b = np.linalg.lstsq(design, target, rcond=None)[0]
        a = (w @ y if location is None else location) - center @ b
        return np.vstack([a, b])

    def solve(w):
        return fit(z[0], r[:, None], w, median), fit(z[1][stable], u, w[stable])

    a, b = solve(np.ones(len(q)))
    predicted = np.maximum(a[0] + z[0] @ a[1:], 0.)
    error = ((r - predicted[:, 0]) / max(median, .1))**2
    error[stable] += np.linalg.norm(b[0] + z[1][stable] @ b[1:] - u, axis=1)**2
    error[stable] /= 2.
    return solve((1. + error)**-.5)


def test_two_pass_deletion_and_rotation():
    torch.set_num_threads(1)
    rng = np.random.default_rng(96)
    n = 16
    patients = np.r_[0, np.arange(n-1)]
    q = torch.from_numpy(rng.normal(size=(n, 2)))
    q[2] = 0.
    q[3] = .02
    q[5] *= 6.
    z = tuple(torch.tensor(rng.normal(size=(n, k)), requires_grad=True) for k in (4, 6))
    refs = torch.from_numpy(np.stack(patient_references(patients, q)))
    coeff = solve_pair(z, q, refs, joint_reweight=True)
    for i in range(n):
        keep = patients != patients[i]
        expected = reference([x.detach().numpy()[keep] for x in z], q.numpy()[keep])
        for actual, target in zip(coeff, expected, strict=True):
            np.testing.assert_allclose(actual[i].detach(), target, atol=1e-11, rtol=1e-11)
    full = solve_pair(z, q, None, joint_reweight=True)
    for actual, target in zip(full, reference([x.detach().numpy() for x in z], q.numpy()), strict=True):
        np.testing.assert_allclose(actual[0].detach(), target, atol=1e-11, rtol=1e-11)
    spin = torch.tensor([[.6, -.8], [.8, .6]], dtype=q.dtype)
    rotated = solve_pair(z, q @ spin, refs, joint_reweight=True)
    torch.testing.assert_close(rotated[0], coeff[0])
    torch.testing.assert_close(rotated[1], coeff[1] @ spin)
    changed = q.clone()
    changed[:2] = 60.
    altered = torch.from_numpy(np.stack(patient_references(patients, changed)))
    other = solve_pair(z, changed, altered, joint_reweight=True)
    for a, b in zip(coeff, other, strict=True):
        torch.testing.assert_close(a[:2], b[:2], atol=0., rtol=0.)
    # The radius fit can only affect the axial fit through the common residual weight.
    grad = torch.autograd.grad(coeff[1][0].square().sum(), z)
    for g in grad:
        assert torch.isfinite(g).all() and g[:2].abs().sum() == 0 and g[2:].abs().sum() > 0


def test_joint_step_and_frozen_case(tmp_path):
    exercise_kernel_step(tmp_path, joint_reweight=True)
