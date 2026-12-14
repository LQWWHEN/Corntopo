"""Check training-only agreement using independently residualized patient contrasts."""
from itertools import combinations

import numpy as np
import torch

from test_split_kernel import exercise_kernel_step
from model.shape_concordance import paired_shape_loss


def test_projected_edges_and_gradient():
    rng = np.random.default_rng(97)
    groups = np.array([0, 0, 1, 2, 3, 4])
    sides = np.array([1, 1, 1, -1, -1, 1])
    ref = np.column_stack([groups[:, None] != groups, np.ones(6), sides])
    shape = (6, 1, 6, 7)
    pre, p, y = rng.normal(size=(3, *shape))
    m = rng.random(shape) > .21
    pre[3] = 1.
    pre[4] = 2.
    losses = []
    for i, j in combinations(range(6), 2):
        if groups[i] == groups[j] or sides[i] != sides[j]:
            continue
        common = m[i] & m[j]
        a, b, z = [(t[i] - t[j])[common] for t in (p, y, pre)]
        features = np.column_stack([np.ones(len(a)), z])
        data = np.column_stack([a, b])
        first, second = (data - features @ np.linalg.lstsq(features, data, rcond=None)[0]).T
        losses.append(np.mean(second**2) * np.mean((first-second)**2) / np.mean(first**2 + second**2))
    pred = torch.tensor(np.where(m, p, np.nan), requires_grad=True)
    target = torch.tensor(np.where(m, y, np.nan))
    args = [torch.tensor(t) for t in (pre, m, ref)]
    score = paired_shape_loss(pred, target, *args)
    np.testing.assert_allclose(score.detach(), np.mean(losses), atol=1e-11, rtol=1e-11)
    score.backward()
    assert torch.isfinite(pred.grad).all() and pred.grad[~m].abs().sum() == 0
    assert pred.grad[m].abs().sum() > 0
    bias = torch.arange(6).reshape(-1, 1, 1, 1)
    shifted = paired_shape_loss(pred + 3*args[0] + bias, target - args[0], *args)
    torch.testing.assert_close(shifted, score)
    ignored = [t[:2] for t in args]
    assert paired_shape_loss(pred[:2], target[:2], *ignored).item() == 0.
    ignored[1] = torch.zeros_like(args[1])
    assert paired_shape_loss(pred, target, args[0], ignored[1], args[2]).item() == 0.


def test_amplitude_and_shape_are_separable():
    # A half-amplitude image has the correct sign, but must retain positive loss.
    y = torch.tensor([[[[1., -1., 1., -1.]]], [[[0., 0., 0., 0.]]]])
    pre = torch.zeros_like(y)
    mask = torch.ones_like(y)
    ref = torch.tensor([[0., 1., .2, 1.], [1., 0., .2, 1.]])
    expected = [2., 1., .2, 0., .2]
    for factor, value in zip((-1., 0., .5, 1., 2.), expected, strict=True):
        loss = paired_shape_loss(factor*y, y, pre, mask, ref)
        torch.testing.assert_close(loss, torch.tensor(value))
    ref[0, -1] = -1.
    assert paired_shape_loss(-y, y, pre, mask, ref).item() == 0.


def test_shape_step_and_frozen_case(tmp_path):
    exercise_kernel_step(tmp_path, joint_reweight=False, paired_shape=True)
