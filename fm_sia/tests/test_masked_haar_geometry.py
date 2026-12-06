"""Analytical checks for masked Haar geometry and the dense input condition."""

from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cddpm'))
from model.masked_haar import (
    HaarCoefficients, coarse_moments, detail_observability, expand_coarse,
    haar_analysis, haar_image_loss, haar_synthesis, make_haar_support, project_off_coarse,
)
from model.masked_haar_detail import ProjectedDenseDetailRefiner


@torch.inference_mode()
def test_all_leaf_patterns_reconstruct_and_preserve_energy():
    powers = (2 ** torch.arange(4)).view(1, 1, 2, 2)
    mask = (torch.arange(16).view(-1, 1, 1, 1) & powers).bool()
    support = make_haar_support(mask, levels=1)
    field = torch.tensor([[[[2., 4.], [6., 8.]]]], dtype=torch.float64).expand_as(mask)
    coefficients = haar_analysis(torch.where(mask, field, torch.nan), support)
    count = ((support.coarse_count > 0).flatten(1).sum(1)
             + detail_observability(support, mask)[0].flatten(1).sum(1))
    assert torch.equal(count, mask.flatten(1).sum(1))
    expected = torch.where(mask, field, 0.)
    torch.testing.assert_close(haar_synthesis(coefficients, support), expected, rtol=0, atol=1e-12)
    energy = coefficients.coarse.square().flatten(1).sum(1) + coefficients.details[0].square().flatten(1).sum(1)
    torch.testing.assert_close(energy, expected.square().flatten(1).sum(1), rtol=0, atol=1e-12)


@torch.inference_mode()
def test_subtree_loss_does_not_penalize_unobserved_leaves_or_coarse_mse():
    mask = torch.zeros((2, 1, 8, 8), dtype=torch.bool)
    mask[0, 0, 0, :2] = mask[0, 0, 1, 0] = True
    observed = mask.clone()
    observed[0, 0, 1, 0] = False
    support = make_haar_support(mask)
    error = torch.full((2, 1, 8, 8), torch.nan, dtype=torch.float64)
    error[0, 0, 0, :2] = torch.tensor([1., 2.], dtype=torch.float64)
    allowed = detail_observability(support, observed)
    assert [int(level.sum()) for level in allowed] == [1, 0, 0]
    assert allowed[0][0, 0, 0, 0, 0]
    loss = haar_image_loss(error, support, observed)
    torch.testing.assert_close(torch.stack(loss[:3]), torch.tensor([2.5625, 2.5, .25], dtype=error.dtype),
                               rtol=0, atol=1e-12)
    assert loss.empty_eyes == 1
    assert loss.pixel_mse <= loss.loss <= 1.25 * loss.pixel_mse

    field = torch.arange(64, dtype=error.dtype).reshape(1, 1, 8, 8)
    mask = field.remainder(5) != 0
    support = make_haar_support(mask)
    coefficients = haar_analysis(field, support)
    reconstructed = haar_synthesis(HaarCoefficients(torch.zeros_like(coefficients.coarse), coefficients.details),
                                    support)
    torch.testing.assert_close(reconstructed, project_off_coarse(field, support), rtol=0, atol=1e-12)
    finer_coarse = make_haar_support(mask, levels=2)
    projected = expand_coarse(coarse_moments(field, finer_coarse), finer_coarse)
    full = haar_image_loss(field, support, mask)
    expected = 1.25 * full.pixel_mse - .25 * projected.square().sum() / mask.sum()
    torch.testing.assert_close(full.loss, expected, rtol=0, atol=1e-12)


class _EchoNativeFront(nn.Module):
    def __init__(self):
        super().__init__()
        self.condition = None

    def forward(self, condition):
        self.condition = condition
        return condition[:, -3:-2].expand(-1, 8, -1, -1)


@torch.inference_mode()
def test_dense_condition_can_distinguish_checkerboard_leaves():
    # The broadcast bands and counts alone are constant for this field.
    axis = torch.arange(16)
    checkerboard = (1 - 2 * (axis[:, None] + axis[None, :]).remainder(2)).float()[None, None]
    support = make_haar_support(torch.ones_like(checkerboard, dtype=torch.bool))
    dense = ProjectedDenseDetailRefiner()
    probe = _EchoNativeFront()
    dense.operator = probe
    dense.readout.weight[0, 0] = 1.
    result = dense(checkerboard, torch.zeros(1, 1, 2, 2), torch.zeros(1, 32, 2, 2), support)
    assert probe.condition.shape == (1, 57, 16, 16)
    assert probe.condition[:, :54].var(dim=(-2, -1)).count_nonzero() == 0
    torch.testing.assert_close(probe.condition[:, -3:-2], checkerboard, rtol=0, atol=0)
    assert probe.condition[0, -2, 0, [0, 7, 8]].tolist() == [-1., 1., -1.]
    assert probe.condition[0, -1, [0, 7, 8], 0].tolist() == [1., -1., 1.]
    torch.testing.assert_close(result, checkerboard, rtol=0, atol=0)
