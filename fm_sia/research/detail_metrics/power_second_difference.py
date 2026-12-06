"""Paired directional second differences on a common native power-map grid."""

from functools import lru_cache

import numpy as np


STEPS = (1, 2, 4, 8)
PIXEL_MM = 0.1
REGIONS = ('whole', 'central_3mm', 'peripheral')
TERMS = ('reference_mse', 'prediction_mse', 'cross', 'error_mse')
ENERGY_EPS = 1e-18


def complete_centers(common, step):
    """Require every point of both native line segments through the center."""
    mask = np.asarray(common, dtype=bool)
    if mask.ndim != 2 or step not in STEPS or min(mask.shape) <= 2*step:
        raise ValueError('Expected a 2D mask large enough for the frozen step')
    rows, cols = mask.shape
    supported = mask[step:rows-step, step:cols-step].copy()
    for offset in range(-step,step+1):
        supported &= mask[step+offset:rows-step+offset,step:cols-step]
        supported &= mask[step:rows-step,step+offset:cols-step+offset]
    r,c = np.nonzero(supported)
    return r+step,c+step


def directional_second_difference(field, rows, cols, step):
    """Return signed horizontal and vertical terms in D/mm² for a physical power map."""
    power = np.asarray(field,dtype=np.float64)
    middle = power[...,rows,cols]
    x = (power[...,rows,cols+step]-middle) - (middle-power[...,rows,cols-step])
    y = (power[...,rows+step,cols]-middle) - (middle-power[...,rows-step,cols])
    return np.stack((x,y),axis=-2) / (PIXEL_MM*step)**2


@lru_cache(maxsize=1)
def central_disk():
    """On the maintained 128 native crop, the scanner vertex is (64,64)."""
    row,col = np.ogrid[:128,:128]
    return (row-64)**2 + (col-64)**2 <= 15**2


def score_eye(corrections, residual, common, step):
    """Return regional per-eye mean energies for identically supported corrections."""
    predicted = np.asarray(corrections,dtype=np.float64)
    observed = np.asarray(residual,dtype=np.float64)
    mask = np.asarray(common,dtype=bool)
    if mask.shape!=(128,128) or observed.shape!=mask.shape or predicted.ndim!=3 or predicted.shape[1:]!=mask.shape:
        raise ValueError('Expected observed and predicted residuals on the same native 128 grid')
    if not np.isfinite(observed[mask]).all() or not np.isfinite(predicted[:,mask]).all():
        raise ValueError('The common domain must have finite measured and predicted powers')
    rows,cols = complete_centers(mask,step)
    disk = central_disk()[rows,cols]
    pred = directional_second_difference(predicted,rows,cols,step)
    true = directional_second_difference(observed,rows,cols,step)
    # Keep the directions separate when squaring and taking products.
    reference = np.broadcast_to(true**2,pred.shape)
    fields = np.stack((reference,pred**2,pred*true,(true-pred)**2),axis=-1)
    regions = (np.ones(len(rows),bool),disk,~disk)
    counts = np.array([int(region.sum()) for region in regions])
    means = np.stack([fields[:,:,region].mean(axis=(1,2)) if np.any(region) else np.full((len(pred),len(TERMS)),np.nan)
                      for region in regions])
    r,a,c,e = np.moveaxis(means,-1,0)
    # Account for rounding across two directional terms per supported center.
    rounding = 16*np.finfo(np.float64).eps * (2*counts[:,None]+2)
    margin = 1e-15 + rounding * (r+a+2*abs(c)+e)
    if np.any(abs(r+a-2*c-e) > margin):
        raise ValueError('The direct and expanded squared errors disagree')
    return means,counts


def readouts(terms):
    """Apply energy ratios to fold-pooled sufficient statistics."""
    r,a,c,e = np.moveaxis(np.asarray(terms,dtype=np.float64),-1,0)

    def divide(num,den):
        return np.divide(num,den,out=np.full_like(num,np.nan),where=den>ENERGY_EPS)

    gain = 2*c-a
    return dict(reference_mse=r,prediction_mse=a,cross=c,error_mse=e,rmse=np.sqrt(e),gain=gain,
                skill=divide(gain,r),energy_ratio=divide(a,r),coherence=divide(c,np.sqrt(r*a)))
