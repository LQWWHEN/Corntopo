"""Pairwise FRONT detail evaluation on finite common pre/post pixels."""

import numpy as np
from scipy.ndimage import gaussian_filter


def masked_gaussian(image, valid, sigma=2.0):
    """Gaussian smoothing without mixing filled background into the valid region."""
    if sigma <= 0:
        raise ValueError('Gaussian sigma must be positive')
    numerator = gaussian_filter(np.where(valid, image, 0.0), sigma, mode='constant')
    denominator = gaussian_filter(valid.astype(np.float64), sigma, mode='constant')
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def paired_statistics(prediction, target, preoperative, mean_change, valid, sigma=2.0):
    """Accumulate one aligned eye in raw diopters for subsequent fold aggregation."""
    prediction, target, preoperative, mean_change = [
        np.asarray(image, dtype=np.float64) for image in (prediction, target, preoperative, mean_change)
    ]
    valid = np.asarray(valid, dtype=bool)
    if valid.ndim != 2 or not valid.any():
        raise ValueError('Expected a nonempty 2D valid mask')
    for image in (prediction, target, preoperative, mean_change):
        if image.shape != valid.shape or not np.isfinite(image[valid]).all():
            raise ValueError('Image shape or valid pixels do not match the mask')

    prediction_residual = prediction[valid] - preoperative[valid] - mean_change[valid]
    target_residual = target[valid] - preoperative[valid] - mean_change[valid]
    error = np.where(valid, prediction - target, 0.0)
    highpass_error = (error - masked_gaussian(error, valid, sigma))[valid]
    horizontal = np.diff(error, axis=1)[valid[:, :-1] & valid[:, 1:]]
    vertical = np.diff(error, axis=0)[valid[:-1] & valid[1:]]

    return dict(
        pixels=int(valid.sum()),
        error_ss=float(np.square(error).sum()),
        residual_target_ss=float(np.square(target_residual).sum()),
        residual_prediction_ss=float(np.square(prediction_residual).sum()),
        residual_dot=float(np.dot(prediction_residual, target_residual)),
        highpass_error_ss=float(np.square(highpass_error).sum()),
        gradient_error_abs=float(np.abs(horizontal).sum() + np.abs(vertical).sum()),
        edges=int(horizontal.size + vertical.size),
    )


def summarize_statistics(records):
    """Pool pixels across eyes of one fold before taking ratios and roots."""
    if not records:
        raise ValueError('Expected at least one eye')
    total = {key: sum(record[key] for record in records) for key in records[0]}
    observed = total['residual_target_ss']
    predicted = total['residual_prediction_ss']
    has_reference = observed > 0
    has_direction = has_reference and predicted > observed * 1e-12
    return dict(
        residual_skill=1 - total['error_ss'] / observed if has_reference else None,
        residual_cosine=total['residual_dot'] / np.sqrt(observed * predicted) if has_direction else None,
        residual_rms_ratio=np.sqrt(predicted / observed) if has_reference else None,
        highpass_rmse_D=np.sqrt(total['highpass_error_ss'] / total['pixels']),
        gradient_mae_D_per_pixel=total['gradient_error_abs'] / total['edges'] if total['edges'] else None,
    )
