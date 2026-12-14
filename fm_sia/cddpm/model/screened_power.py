"""Screened integration of meridional gradient attenuation on measured preoperative cells."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from model.curvature_flow import CurvatureFlow


class ScreenedGradient(nn.Module):
    """Discrete cell derivatives have orthonormal rows. Each pixel belongs to at most four cells."""

    def __init__(self):
        super().__init__()
        # Coordinates point right and up, whereas the row index increases downwards.
        stencil = .5 * torch.tensor([[[[-1., 1.], [-1., 1.]]], [[[1., 1.], [-1., -1.]]]])
        self.register_buffer('stencil', stencil, persistent=False)

    def gradient(self, image, cells):
        return F.conv2d(image, self.stencil) * cells

    def adjoint(self, field, cells):
        return F.conv_transpose2d(field * cells, self.stencil)

    def solve(self, rhs, cells):
        """Apply (I + D^T D)^-1 by a degree-14 Chebyshev polynomial on [1,5]."""
        def scaled(x):
            return .5 * self.adjoint(self.gradient(x, cells), cells) - x

        ratio = (math.sqrt(5.) - 3.) / 2
        previous, current = rhs, scaled(rhs)
        result = previous + (2 * ratio) * current
        for n in range(2, 15):
            previous, current = current, 2 * scaled(current) - previous
            result = result + (2 * ratio**n) * current
        return result / math.sqrt(5.)

    @staticmethod
    def guidance(gradient, rates, vector, magnitude):
        """Decompose into the mean attenuation and its zero-trace double-angle component."""
        dx, dy = gradient.split(1, 1)
        parallel, perpendicular = rates.split(1, 1)
        common = .5 * (parallel + perpendicular)
        contrast = .5 * (parallel - perpendicular)
        x, y = (vector / (1. + magnitude[:, None]))[:, :, None, None].split(1, 1)
        oriented = torch.cat((x*dx + y*dy, y*dx - x*dy), dim=1)
        return -common * gradient, -contrast * oriented

    def forward(self, reference_D, known, logits, vector, magnitude, controls=False):
        cells = (F.avg_pool2d(known, 2, stride=1) == 1).to(reference_D)
        ref = torch.where(known.bool(), reference_D, 0.)
        gradient = self.gradient(ref, cells)
        rates = F.avg_pool2d(logits, 2, stride=1).sigmoid()
        common, anisotropic = self.guidance(gradient, rates, vector, magnitude)
        delta = self.solve(self.adjoint(common + anisotropic, cells), cells)
        if controls:
            return delta, self.solve(self.adjoint(common, cells), cells)
        return delta


class ScreenedPowerFlow(CurvatureFlow):
    """Use the parent's constant source and a zero-mean adjustment on each observed component."""

    def __init__(self, args, stats):
        super().__init__(args, stats)
        self.screen = ScreenedGradient()

    def components(self, pre, clinical, pre_mask, controls):
        known = pre_mask.to(pre)
        pre = torch.where(known.bool(), pre, 0.)
        reference = pre + self.reference(pre, known)
        features = self.condition_encoder(pre)
        polar = self.predict_polar(features, clinical)
        spatial = self.unet.prepare_condition(features, clinical)
        coeff = self.unet.velocity(torch.cat((reference, spatial), dim=1))
        smooth = self.grid.smooth(coeff[:, :1], known)
        correction = self.screen(reference*self.scale, known, coeff[:, 1:3], polar[0], polar[1], controls)
        return reference, smooth, correction, polar

    def fields(self, pre, clinical, pre_mask, training_reference=None):
        ref, smooth, delta, polar = self.components(pre, clinical, pre_mask, False)
        return ref, smooth + delta, None, polar

    @torch.no_grad()
    def sample(self, pre, clinical=None, noise=None, steps=None, method=None, pre_mask=None):
        if (method or self.method) != 'euler':
            raise ValueError('Screened power uses the registered constant source')
        ref, smooth, (full, isotropic), (q, radius, _) = self.components(pre, clinical, pre_mask, True)
        return dict(pred=ref + (smooth + full) / self.scale,
                    pred_isotropic=ref + (smooth + isotropic) / self.scale,
                    pred_no_screen=ref + smooth / self.scale,
                    sia_vector=q, sia=radius, sia_state=(q - self.sia_mean) / self.sia_std)
