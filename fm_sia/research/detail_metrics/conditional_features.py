"""Within-laterality, between-patient change contrasts in pixel or LPIPS feature space.

All features for one fold must use the same support and representation. No fitted
transform or patient-specific parameter is transferred between folds.
"""

from itertools import combinations

import numpy as np


def eligible_pairs(patients, laterality):
    """One unordered pair per two eyes of the same side in different patients."""
    if len(patients) != len(laterality):
        raise ValueError("Each eye needs a group and laterality")
    pairs = [(i, j) for i, j in combinations(range(len(patients)), 2)
             if patients[i] != patients[j] and laterality[i] == laterality[j]]
    if not pairs:
        raise ValueError("No eligible between-patient pairs")
    return np.asarray(pairs).T


def matched_support(pre_valid, post_valid):
    """One central support per partition and fold, identical for all images."""
    from scipy.ndimage import distance_transform_edt

    valid = np.asarray(pre_valid, bool) & np.asarray(post_valid, bool)
    if valid.ndim != 3 or valid.shape[1:] != (128, 128):
        raise ValueError("Expected native images")
    mask = valid[:, 32:96, 32:96].all(axis=0)
    if not mask.any():
        raise ValueError("No shared central support")
    grid = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return mask, (32 + grid[0], 32 + grid[1])


def calibrated_features(network, patches):
    """Factor frozen, nonnegative LPIPS-Alex 0.1 heads into Euclidean features.

    Input patches are normalized to the train-fold range and shaped N,1,64,64.
    Squared distance reproduces the spatially averaged LPIPS score on that support.
    """
    import lpips
    import torch

    if network.training or network.version != "0.1" or network.spatial or not network.lpips:
        raise ValueError("Use a frozen non-spatial LPIPS v0.1 model in evaluation mode")
    result = []
    with torch.inference_mode():
        for block in patches.split(24):
            rgb = block.clamp(0, 1).repeat(1, 3, 1, 1) * 2 - 1
            features = network.net.forward(network.scaling_layer(rgb))
            layers = []
            for layer, head in zip(features, network.lins, strict=True):
                weight = next(head.parameters()).detach()
                if weight.shape != (1, layer.size(1), 1, 1) or torch.any(weight < 0):
                    raise ValueError("Head does not define a nonnegative channel weighting")
                scale = torch.sqrt(weight / (layer.size(2) * layer.size(3)))
                layers.append((lpips.normalize_tensor(layer) * scale).flatten(start_dim=1))
            result.append(torch.cat(layers, dim=1).cpu().numpy())
    return np.concatenate(result).astype(np.float64)


class PairedChange:
    """Project inter-eye differences off both fixed baselines, using small Gram matrices."""

    def __init__(self, pre, pre_plus_mean, observed, pairs):
        self.i, self.j = pairs
        self.reference = tuple(np.asarray(a, dtype=np.float64) for a in (pre, pre_plus_mean))
        self.observed = np.asarray(observed, dtype=np.float64)
        if self.observed.ndim != 2 or any(a.shape != self.observed.shape for a in self.reference):
            raise ValueError("Use row-aligned feature matrices")
        p, b = self.reference
        pp, pb, bb = self._inner(p, p), self._inner(p, b), self._inner(b, b)
        gram = np.stack([pp, pb, pb, bb], axis=-1).reshape(-1, 2, 2)
        self.inverse = np.linalg.pinv(gram, rcond=1e-10, hermitian=True)
        self.y_ref = self._ref_product(self.observed)
        self.yy = self._adjust(self.observed, self.observed, self.y_ref, self.y_ref)
        if self.yy.sum() <= 0:
            raise ValueError("No eligible change beyond the fixed span")

    def _inner(self, a, b):
        # Diagonals of (a_i-a_j) dot (b_i-b_j), avoiding pair-by-feature arrays.
        # A shared translation cancels from every inter-eye difference.
        # Removing it first makes a repeated template exactly zero even when
        # BLAS changes accumulation order at the end of a matrix block.
        m = (a - a[:1]) @ (b - b[:1]).T
        i, j = self.i, self.j
        return m[i, i] + m[j, j] - m[i, j] - m[j, i]

    def _ref_product(self, a):
        return np.stack([self._inner(a, x) for x in self.reference], axis=-1)

    def _adjust(self, a, b, left, right):
        raw = self._inner(a, b)
        component = np.einsum("ni,nij,nj->n", left, self.inverse, right)
        residual = raw - component
        # Treat cancellation at the numerical projection tolerance as a tie.
        return np.where(np.abs(residual) <= 1e-10 * np.maximum(1.0, np.abs(raw)), 0.0, residual)

    def score(self, predicted):
        x = np.asarray(predicted, dtype=np.float64)
        if x.shape != self.observed.shape or not np.isfinite(x).all():
            raise ValueError("Prediction and observation feature matrices differ")
        x_ref = self._ref_product(x)
        xx = self._adjust(x, x, x_ref, x_ref)
        xy = self._adjust(x, self.observed, x_ref, self.y_ref)
        if min(xx.min(), self.yy.min()) < -1e-8:
            raise ArithmeticError("Negative residual energy")
        xx = np.maximum(xx, 0.0)
        yy = np.maximum(self.yy, 0.0)
        xy = np.where((xx == 0) | (yy == 0), 0.0, xy)
        mean_hit = np.mean(np.where(xy == 0, 0.5, (xy > 0).astype(float)))
        energy = float(yy.sum())
        return dict(pairs=len(xy), skill=float((2 * xy.sum() - xx.sum()) / energy),
                    accuracy=float(mean_hit), rms_ratio=float(np.sqrt(xx.sum() / energy)),
                    projected_target_energy=energy / len(xy))
