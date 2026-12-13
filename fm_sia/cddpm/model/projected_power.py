"""Eye-specific operator splitting of the power velocity into two orthogonal fields."""

import torch
from torch.nn import functional as F

from model.curvature_flow import CurvatureFlow


def gaussian(fields, sigma):
    """Separable zero-extended Gaussian on a stack of masked fields and their mask."""
    r = 4 * sigma
    offsets = torch.arange(-r, r + 1, device=fields.device, dtype=fields.dtype)
    kernel = torch.exp(-0.5 * (offsets / sigma).square())
    kernel = (kernel / kernel.sum()).view(1, 1, 1, -1)
    stack = fields.flatten(0, 1).unsqueeze(1)
    stack = F.conv2d(stack, kernel, padding=(0, r))
    stack = F.conv2d(stack, kernel.transpose(2, 3), padding=(r, 0))
    return stack.reshape_as(fields)


@torch.no_grad()
def preoperative_frame(pre, mean_change, known):
    """Form the nine input-only columns. A per-eye 9 x 9 solve avoids dense pixel matrices."""
    support = known.bool()
    weight = support.double()
    fields = torch.where(support, torch.cat([pre, mean_change], dim=1), 0.).double()
    stack = torch.cat([fields, weight], dim=1)
    columns = [weight, fields]
    for sigma in (1, 2, 4):
        filtered = gaussian(stack, sigma)
        low = filtered[:, :2] / filtered[:, 2:].clamp_min(1e-12)
        columns.append((fields - low) * weight)
    rows = torch.cat(columns, dim=1).flatten(2)
    norms = rows.norm(dim=2, keepdim=True)
    useful = norms > (1e-12 * norms.amax(dim=1, keepdim=True))
    rows = torch.where(useful, rows / norms.clamp_min(1e-15), 0.)
    gram = rows @ rows.mT
    inverse = torch.linalg.pinv(gram, rtol=1e-10, hermitian=True)
    return rows, inverse


def project(field, frame):
    """Orthogonal map with differentiable dependence on the predicted velocity."""
    rows, inverse = frame
    coeff = inverse @ (rows @ field.flatten(2).mT.double())
    return (rows.mT @ coeff).mT.reshape_as(field).to(field)


class ProjectedPowerFlow(CurvatureFlow):
    """Keep the parent's smooth source only outside the simple per-eye correction space."""

    def fields(self, pre, clinical, pre_mask, training_reference=None):
        known = pre_mask.to(pre)
        pre = torch.where(known.bool(), pre, 0.)
        mean = self.reference(pre, known)
        reference = pre + mean
        frame = preoperative_frame(pre, mean, known)
        features = self.condition_encoder(pre)
        polar = self.clinical_prediction(features, clinical, pre, known, training_reference)
        spatial = self.unet.prepare_condition(features, clinical)
        coeff = self.unet.velocity(torch.cat([reference, spatial], dim=1))
        smooth = self.grid.smooth(coeff[:, :1], known)
        # s + Pi(g - s) = Pi(g) + (I - Pi)s. Distinct heads prevent identity cancellation.
        source = smooth + project(coeff[:, 1:2] - smooth, frame)
        return reference, source, None, polar
