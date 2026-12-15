"""Check the two-coordinate fit against a full real design and exercise the frozen readout."""

import numpy as np
import torch

from test_split_kernel import exercise_kernel_step, patient_references, polar, solve_pair
from model.meridian_residual import meridian, rotate


def test_meridian_strength_and_sign():
    raw = torch.zeros(4, 34, dtype=torch.double)
    values = raw[:, -15:].view(4, 3, 5)
    values[0, :, 3] = -.025
    values[1, :, 4] = -.025
    values[2, :, 3] = torch.tensor([-.01, .01, 0.])
    axis = meridian(raw, 10.)
    expected = torch.eye(2, dtype=raw.dtype) / np.sqrt(1.01)
    torch.testing.assert_close(axis[:2], expected)
    torch.testing.assert_close(axis[2:], torch.zeros_like(axis[2:]))
    control = meridian(raw, 10., isotropic=True)
    torch.testing.assert_close(control[:, 0], axis.norm(dim=1))
    assert (control[:, 1] == 0).all()
    torch.testing.assert_close(rotate(axis[:2], expected.flip(1)), expected[[1, 1]] / np.sqrt(1.01))


def test_explicit_patient_deleted_fit_and_direction():
    torch.set_num_threads(1)
    rng = np.random.default_rng(100)
    radius, phase = [torch.tensor(rng.normal(size=(24, p)), requires_grad=True) for p in (5, 8)]
    truth = torch.tensor(rng.normal(size=(24, 2)))
    truth[3] = torch.tensor([.02, -.04])
    frame = torch.tensor(rng.uniform(-.6, .6, (24, 2)))
    groups = [j // 2 for j in range(24)]
    refs = torch.tensor(np.stack(patient_references(groups, truth)))
    fit = solve_pair((radius, phase), truth, refs, frame=frame)
    base = solve_pair((radius, phase), truth, refs)
    torch.testing.assert_close(fit[0], base[0])
    torch.testing.assert_close(fit[1][:, :9], base[1])
    mask = (np.asarray(groups) != 0) & (truth.norm(dim=1).numpy() >= .1)
    v = truth.numpy()[mask]
    design = np.c_[np.ones(mask.sum()), phase.detach().numpy()[mask]]
    response = v / np.linalg.norm(v, axis=1)[:, None] - design @ base[1][0].detach().numpy()
    z = np.c_[np.ones(mask.sum()), radius.detach().numpy()[mask]]
    rotation = np.array([[[a,-b],[b,a]] for a,b in frame.numpy()[mask]])
    matrix = np.vstack([np.kron(row, block) for row,block in zip(z,rotation,strict=True)])
    explicit = np.linalg.solve(matrix.T @ matrix + .2*mask.sum()*np.eye(12), matrix.T @ response.ravel())
    np.testing.assert_allclose(fit[1][0, 9:].detach().numpy(), explicit.reshape(-1,2), atol=1e-12)
    other = truth.clone()
    other[:2] = torch.tensor([[.0, .0], [-77., 23.]])
    refs2 = torch.tensor(np.stack(patient_references(groups, other)))
    changed = solve_pair((radius, phase), other, refs2, frame=frame)
    for a,b in zip(fit,changed,strict=True):
        torch.testing.assert_close(a[:2], b[:2])
    vector, length, angle = polar((radius,phase), fit, frame=frame)
    torch.testing.assert_close(length, polar((radius,phase),base)[1])
    torch.testing.assert_close(length, vector.norm(dim=1))
    grads = torch.autograd.grad(angle.cos().sum(), (radius,phase))
    assert all(g.isfinite().all() and g.abs().sum() > 0 for g in grads)


def test_serialized_direction_control(tmp_path):
    exercise_kernel_step(tmp_path, joint_reweight=False, meridian_residual=True)
