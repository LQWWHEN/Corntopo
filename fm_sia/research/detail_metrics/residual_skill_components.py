"""Separate positive alignment from scale error using existing fold scores."""

from math import isclose, isfinite


def decompose_residual_skill(fold):
    """Read one unrounded paired_metrics fold. No estimated rescaling is applied."""
    skill = fold['residual_skill']
    c = fold['residual_cosine']
    r = fold['residual_rms_ratio']
    if skill is None or r is None:
        return None
    if not (isfinite(skill) and isfinite(r) and r >= 0):
        raise ValueError('Expected finite skill and a nonnegative RMS ratio')
    if c is None:
        # paired_metrics suppresses the angle below a relative energy of 1e-12.
        # Tiny nonzero fields can still have an unknown directional contribution.
        if r <= 1e-12 and abs(skill) <= 3e-12:
            return dict(signal=0., penalty=0.)
        return None
    if not (-1.-1e-12 <= c <= 1.+1e-12):
        raise ValueError('Expected a residual cosine in [-1, 1]')
    signal = max(c, 0.) ** 2
    penalty = (r - c) ** 2 if c >= 0 else r * (r - 2 * c)
    if not isclose(signal - penalty, skill, rel_tol=1e-8, abs_tol=1e-8):
        raise ValueError('Residual scores must use the same fold, support and reference')
    return dict(signal=signal, penalty=penalty)
