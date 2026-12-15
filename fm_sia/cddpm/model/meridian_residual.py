"""Local direction residuals fitted in a preoperative double-angle frame."""

import torch


def meridian(raw, scale, *, isotropic=False):
    """Use the three demeaned power harmonics, without shifting image coordinates."""
    ring = raw[:, -15:].reshape(-1, 3, 5)
    vectors = (-4. * scale) * ring[:, :, 3:5]
    energy = vectors.square().sum(-1).mean(1, keepdim=True)
    axis = vectors.mean(1) * (energy + .1**2).rsqrt()
    if isotropic:
        return torch.stack((axis.norm(dim=1), torch.zeros_like(axis[:, 0])), dim=1)
    return axis


def rotate(axis, local, *, transpose=False):
    """Apply the scaled rotation or its transpose. Suppress incoherent meridians."""
    a, b = axis.unbind(-1)
    x, y = local.unbind(-1)
    if transpose:
        b = -b
    return torch.stack((a*x - b*y, b*x + a*y), dim=-1)


def fit_residual(radius, axis, residual, included, penalty):
    """One solve per retained support. The two coordinates share the same Gram matrix."""
    features = torch.cat((torch.ones_like(radius[:, :1]), radius), dim=-1)
    weights = included / included.sum(1, keepdim=True)
    left = (weights[..., None] * features[None]).transpose(1, 2)
    gram = left @ (features * axis.square().sum(1, keepdim=True))
    cross = left @ rotate(axis, residual, transpose=True)
    eye = torch.eye(features.shape[1], dtype=features.dtype, device=features.device)
    return torch.linalg.solve(gram + penalty * eye, cross)
