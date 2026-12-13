"""Skew exchange of orthogonal second differences in the two-scale power flow."""

import torch
from torch.nn import functional as F

from model.curvature_flow import CurvatureFlow, PowerStencils


class ExchangeStencils(PowerStencils):
    # ||A|| <= sqrt(8); the sum beyond order 16 is below 1e-8 times ||v0||.
    prefix_order = 16

    def weights(self, logits, known, mode):
        if mode != 'exchange':
            raise ValueError('The paired-direction flow requires exchange mode')
        damping = super().weights(logits, known, 'pooled')
        a, b = damping[:, 0::2], damping[:, 1::2]
        support = ((a > 0) & (b > 0)).to(logits)
        # A constant logit contrast cannot distinguish locations. Center on
        # crosses having both stencils, independently for the two spacings.
        contrast = logits[:, 0::2] - logits[:, 1::2]
        shift = (contrast * support).sum((-2, -1), keepdim=True) / support.sum((-2, -1), keepdim=True).clamp_min(1)
        harmonic = (2 * a * b) / (a + b).clamp_min(torch.finfo(logits.dtype).tiny)
        coupling = harmonic * (contrast - shift).tanh()
        return damping, coupling

    def apply_rate(self, field, weights):
        damping, coupling = weights
        diff = F.conv2d(field, self.derivative, padding=2)
        dx, dy = diff[:, 0::2], diff[:, 1::2]
        crossed = torch.stack((coupling * dy, -coupling * dx), dim=2).flatten(1, 2)
        return F.conv_transpose2d(damping * diff + crossed, self.derivative, padding=2)


class ExchangeFlow(CurvatureFlow):
    """Keep the parent's source and dissipation. Also return a zero-exchange readout."""

    def __init__(self, args, stats):
        super().__init__(args, stats)
        self.grid = ExchangeStencils()

    @torch.no_grad()
    def sample(self, pre, clinical=None, noise=None, steps=None, method=None, pre_mask=None):
        if (method or self.method) != 'euler':
            raise ValueError('Exchange flow requires Euler integration')
        reference, source, weights, (q, magnitude, _) = self.fields(pre, clinical, pre_mask)

        def integrate(coefficients):
            initial = source - self.grid.apply_rate(reference * self.scale, coefficients)
            return reference + self.grid.integrate(initial, coefficients, steps or self.sample_steps) / self.scale

        damping, coupling = weights
        return dict(pred=integrate(weights), pred_no_exchange=integrate((damping, torch.zeros_like(coupling))),
                    sia_vector=q, sia=magnitude, sia_state=(q - self.sia_mean) / self.sia_std)
