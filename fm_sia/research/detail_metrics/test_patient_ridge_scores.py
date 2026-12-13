"""Check gain, nonzero coverage, half-turn wrap and patient-cluster resampling."""

import numpy as np

try:
    from .patient_ridge_scores import ANCHOR, CONTROL, TRIAL, eye_rows, reduce_totals, summarize
except ImportError:
    from patient_ridge_scores import ANCHOR, CONTROL, TRIAL, eye_rows, reduce_totals, summarize


def test_centred_gain_and_undefined_axes():
    def vectors(radius, axis):
        angle = np.radians(np.asarray(axis)*2.)
        return np.asarray(radius)[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    truth = vectors([0., .05, .4, 1.2], [1., 26., 179., 42.])
    pred = vectors([.2, 0., .6, 0.], [85., 70., 1., 122.])
    actual = reduce_totals(eye_rows(pred, truth).sum(0))
    assert actual['n']==4 and actual['stable']==2 and actual['nonzero']==3
    assert actual['undefined']==2 and actual['stable_undefined']==1
    np.testing.assert_allclose(actual['Axis_nonzero_MAE_deg'], (90 + 2 + 90)/3.)
    np.testing.assert_allclose(actual['Axis_ge_0p1D_MAE_deg'], 46.)
    r, t = [np.linalg.norm(q,axis=1) for q in (pred,truth)]
    np.testing.assert_allclose(actual['centered_gain'], 1 - np.var(r-t)/np.var(t))
    # Keep the same three-fold patients. Every patient has two distinct stable magnitudes.
    ids = np.repeat(np.arange(24),2)
    magnitude = np.linspace(.25, 1.5, len(ids))
    axis = np.linspace(2., 173., len(ids))
    target = vectors(magnitude, axis)
    fixed = vectors(np.full_like(magnitude,.5), axis)
    wrong = vectors(2.-magnitude, axis)
    correct = vectors(magnitude+.1, axis)
    models = {TRIAL:correct, CONTROL:fixed, ANCHOR:wrong}
    out = summarize([(ids, target, models)]*3, list(models))
    assert out['patients']==24 and out['bootstrap_draws']==2000
    assert out['individual_gain'] and out['adaptive_gain'] and not out['both_clinical_means']
    for n, expected in [(TRIAL,1.),(CONTROL,0.),(ANCHOR,-3.)]:
        scores = out['aggregates'][n]
        np.testing.assert_allclose(scores['centered_gain']['ci95'],expected,atol=1e-11)
    np.testing.assert_allclose(out['aggregates'][TRIAL]['bias']['mean'], .1)
