"""Phase-sensitive paired frequency readouts on a fully observed native patch."""

from functools import lru_cache

import numpy as np


SIDE = 64
PIXEL_MM = 0.1
CROP = slice(32, 96)
PHASE_DRAWS = 32
PHASE_SEED = 2048
ENERGY_EPS_D2 = 1e-24
BANDS = ('DC', 'low', 'mid', 'high', 'finest', 'corner', 'detail', 'all_AC')
TERMS = ('reference_D2', 'prediction_D2', 'cross_D2', 'phase_cross_D2', 'error_D2')
WINDOW = np.outer(np.hanning(SIDE), np.hanning(SIDE))
WINDOW_SUM = float(WINDOW.sum())
WINDOW_ENERGY = float(np.square(WINDOW).sum())


@lru_cache(maxsize=1)
def bands():
    """Use integer lattice radii to place bins exactly on protocol boundaries."""
    index = np.arange(SIDE)
    k = np.where(index < SIDE // 2, index, index - SIDE)
    radius2 = k[:, None] ** 2 + k[None, :] ** 2
    low = (radius2 > 0) & (radius2 < 4 ** 2)
    mid = (radius2 >= 4 ** 2) & (radius2 < 8 ** 2)
    high = (radius2 >= 8 ** 2) & (radius2 < 16 ** 2)
    finest = (radius2 >= 16 ** 2) & (radius2 <= 32 ** 2)
    return low, mid, high, finest, radius2 > 32 ** 2, high | finest, radius2 > 0


@lru_cache(maxsize=1)
def phase_controls():
    """A fixed Hermitian unit phase bank independent of either measured map."""
    generator = np.random.default_rng(PHASE_SEED)
    white = generator.standard_normal((PHASE_DRAWS, SIDE, SIDE))
    spectrum = np.fft.fft2(white, axes=(-2, -1), norm='ortho')
    modulus = np.abs(spectrum)
    phase = np.divide(spectrum, modulus, out=np.ones_like(spectrum), where=modulus != 0)
    phase[:, 0, 0] = 1
    return phase


def windowed(field):
    """Keep the signed taper-weighted DC separate from the actual AC array."""
    mean = float(np.sum(WINDOW * field) / WINDOW_SUM)
    return mean, WINDOW * (field - mean)


@lru_cache(maxsize=1)
def mean_phase():
    return phase_controls().mean(axis=0)


def score_eye(predicted_correction, true_residual):
    """Return D² sufficient statistics, rows in BANDS order and columns in TERMS order."""
    pred, target = (np.asarray(field, dtype=np.float64) for field in (predicted_correction, true_residual))
    if any(field.shape != (SIDE, SIDE) or not np.isfinite(field).all() for field in (pred, target)):
        raise ValueError('Expected completely observed, aligned central patches')
    dc_pred, pred = windowed(pred)
    dc_true, target = windowed(target)
    df, rf = (np.fft.fft2(field, norm='ortho') for field in (pred, target))
    cross = df * rf.conjugate()
    null_cross = (cross * mean_phase()).real
    band_terms = np.stack((np.abs(rf)**2, np.abs(df)**2, cross.real, null_cross, np.abs(rf-df)**2))
    ac = np.asarray([band_terms[:, keep].sum(axis=1) / WINDOW_ENERGY for keep in bands()])
    direct = np.asarray([np.square(target).sum(), np.square(pred).sum(), np.sum(target*pred),
                         np.square(target-pred).sum()]) / WINDOW_ENERGY
    tolerance = 1e-18 + 2e-13 * max(direct[0],direct[1])
    if (np.max(np.abs(ac[-1, (0,1,2,4)] - direct)) > tolerance
            or np.max(np.abs(ac[:5].sum(axis=0) - ac[-1])) > tolerance
            or np.max(np.abs(ac[:, 0] + ac[:, 1] - 2*ac[:, 2] - ac[:, 4])) > tolerance):
        raise ValueError('Windowed AC Parseval or paired squared-error identity failed')
    dc = [dc_true**2, dc_pred**2, dc_true*dc_pred, 0., (dc_true-dc_pred)**2]
    return np.vstack((dc, ac))


def readouts(energies):
    """Convert pooled eye/patient energies to paired skills and marginal diagnostics."""
    values = np.asarray(energies, dtype=np.float64)
    if values.shape[-2:] != (len(BANDS), len(TERMS)):
        raise ValueError('Unexpected aggregate frequency terms')
    reference, prediction, cross, phase_cross, error = np.moveaxis(values, -1, 0)

    def divide(num, den):
        return np.divide(num, den, out=np.full_like(num, np.nan), where=den > ENERGY_EPS_D2)

    gain = 2*cross - prediction
    skill = divide(gain, reference)
    coherence = divide(cross, np.sqrt(reference*prediction))
    phase_skill = divide(2*phase_cross - prediction, reference)
    phase_expectation = divide(-prediction, reference)
    phase_advantage = divide(2*(cross-phase_cross), reference)
    ac_total = np.broadcast_to(reference[..., -1:], reference.shape)
    contribution = divide(gain,ac_total)
    reference_share = divide(reference,ac_total)
    for array in (phase_skill, phase_expectation, phase_advantage, contribution, reference_share):
        array[..., 0] = np.nan
    return dict(reference_D2=reference,prediction_D2=prediction,cross_D2=cross,error_D2=error,gain_D2=gain,
                skill=skill,energy_ratio=divide(prediction,reference),coherence=coherence,
                phase_skill=phase_skill,phase_expected_skill=phase_expectation,phase_advantage=phase_advantage,
                reference_AC_share=reference_share,skill_contribution_to_all_AC=contribution)
