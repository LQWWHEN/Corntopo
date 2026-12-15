"""Paired spatial errors and center patches from archived preoperative predictions."""
import math

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from skimage.metrics import structural_similarity


def radial_masks():
    """Native 0.1 mm grid after center cropping a 141-square scan to 128-square."""
    pixels = np.arange(128) - 64
    radius = np.hypot(pixels[:, None], pixels[None, :]) * .1
    return {'all': np.ones_like(radius, dtype=bool), 'central': radius <= 2,
            'middle': (radius > 2) & (radius <= 4), 'outer': radius > 4}


def block_sum(values):
    return values.reshape(16, 8, 16, 8).sum(axis=(1, 3))


def center_indices(valid):
    nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return tuple(nearest[:, 32:96, 32:96]), bool(valid[32:96, 32:96].all())


def spatial_scores(y, predictions, valid, scale, masks):
    """One eye. SSIM window eligibility is independent of the radial cut points."""
    if (y.shape != (128, 128) or valid.shape != y.shape or valid.dtype != bool or not valid.any()
            or not np.isfinite(y[valid]).all() or not np.isfinite(scale) or scale <= 0):
        raise ValueError('Invalid spatial domain')
    win = binary_erosion(valid, np.ones((7, 7), dtype=bool), border_value=0)
    result = {}
    by_cell = {}
    for name, p in predictions.items():
        if p.shape != y.shape or not np.isfinite(p[valid]).all():
            raise ValueError('Invalid saved prediction')
        diff = np.where(valid, p.astype(float) - y.astype(float), 0.)
        _, smap = structural_similarity(np.where(valid, y, 0.), np.where(valid, p, 0.),
                                        data_range=1., win_size=7, full=True)
        by_cell[name] = block_sum(np.abs(diff)) * scale
        stats = {}
        for band, mask in masks.items():
            use = valid & mask
            centers = win & mask
            err = diff[use]
            stats[band] = [int(use.sum()), np.abs(err).sum(), np.square(err).sum(),
                           float(smap[centers].mean()) if centers.any() else None]
        result[name] = stats
    return result, by_cell, block_sum(valid)


def aggregate(records, scale, baseline='P+M'):
    """Aggregate errors over pixels and SSIM over eyes, then compute fold PSNR."""
    summary = {}
    for name in records[0]:
        summary[name] = {}
        for band in records[0][name]:
            n, absolute, square, similarity = zip(*(r[name][band] for r in records), strict=True)
            ss = [x for x in similarity if x is not None]
            total = sum(n)
            if not total or not ss:
                raise ValueError('No pixels or SSIM window centers in this fold')
            mae = sum(absolute) / total
            mse = sum(square) / total
            ref = sum(r[baseline][band][2] for r in records)
            gain = (1. - sum(square) / ref) if ref > 0 else None
            summary[name][band] = dict(PSNR=-10*math.log10(max(mse, 1e-12)),
                SSIM=float(np.mean(ss)), RMSE=math.sqrt(mse), MAE=mae,
                MAE_D=mae*scale, residual_skill=gain, pixels=total, ssim_eyes=len(ss))
    return summary


def error_map(records, counts, minimum=30, baseline='P+M'):
    """Only return cell-wise improvements for cells with enough eyes in the fold."""
    counts = np.stack(counts)
    valid = (counts > 0).sum(axis=0) >= minimum
    total = counts.sum(axis=0)
    reference = np.sum([r[baseline] for r in records], axis=0)
    result = {}
    for name in records[0]:
        gain = reference - np.sum([r[name] for r in records], axis=0)
        gain = 1000. * gain / np.maximum(total, 1)
        result[name] = [[float(value) if show else None for value, show in zip(row, ok, strict=True)]
                        for row, ok in zip(gain, valid, strict=True)]
    return result
