"""Estimate low angular moments on the observed pupil and express them on the full rings."""

import numpy as np
import torch
from torch import nn


class ApertureMoments(nn.Module):
    """Fit two radial nuisance terms and four angular terms on each preoperative support."""

    def __init__(self, grid):
        super().__init__()
        rings = grid.detach().cpu().numpy().reshape(3, 5, -1)
        mass = rings[:, 0]
        angular = rings[:, 1:] / np.where(mass[:, None] > 0., mass[:, None], 1.)
        row, col = np.indices((128, 128))
        radius_sq = (((row - 64)**2 + (col - 64)**2) / 45.**2).reshape(1, -1)

        def center(v):
            return v - (v * mass).sum(-1, keepdims=True)

        def normalize(v):
            return v / np.sqrt((mass * v**2).sum(-1, keepdims=True))

        linear = normalize(center(radius_sq))
        quartic = center(radius_sq**2)
        second = normalize(quartic - linear * (mass * linear * quartic).sum(-1, keepdims=True))
        basis = np.concatenate((linear[:, None], second[:, None], angular), axis=1)
        i, j = np.triu_indices(6)
        factors = np.concatenate((np.ones_like(mass[:, None]), basis, basis[:, i] * basis[:, j]), axis=1)
        lookup = np.empty((6, 6), dtype=np.int64)
        lookup[i, j] = lookup[j, i] = np.arange(len(i))
        penalty = np.diag([1e-7, 1e-7, .05, .05, .05, .05])
        ac = angular - (angular * mass[:, None]).sum(-1, keepdims=True)
        full = (ac * mass[:, None]) @ ac.transpose(0, 2, 1)
        arrays = dict(geometry=(mass[:, None] * factors).reshape(-1, mass.shape[-1]),
                      signal=(mass[:, None] * factors[:, :7]).reshape(-1, mass.shape[-1]),
                      lookup=lookup, penalty=penalty, full=full + penalty[2:, 2:])
        for name, data in arrays.items():
            self.register_buffer(name, torch.from_numpy(data), persistent=False)

    def forward(self, pre, mask):
        visible = mask.bool()
        known = visible.flatten(1).to(self.geometry)
        image = torch.where(visible, pre, 0.).flatten(1).to(self.signal)
        sums = (known @ self.geometry.T).reshape(-1, 3, 28)
        moment = (image @ self.signal.T).reshape(-1, 3, 7)
        # Center on each observed ring. Do not divide the information matrix by
        # visible mass, so a nearly absent ring carries little angular signal.
        total = sums[..., 1:7]
        mean = total / sums[..., :1].clamp_min(1e-15)
        gram = sums[..., 7:][..., self.lookup] - total[..., :, None] * mean[..., None, :]
        rhs = moment[..., 1:] - mean * moment[..., :1]
        beta = torch.linalg.solve(gram + self.penalty, rhs[..., None])
        return (self.full @ beta[..., 2:, :]).squeeze(-1)
