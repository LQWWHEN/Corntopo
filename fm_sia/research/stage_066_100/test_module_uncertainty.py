"""Synthetic checks of clustering, scaling, fold order and eligibility."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from module_uncertainty import SEED, pack_eye, summarize


def test_paired_eye_and_fold_multiplicity():
    people = np.arange(40)
    patients = np.repeat(people, 2)
    pairs = [(i,j) for i in people for j in people if i < j]
    wins = np.array([[.5, float(i < 5), .5] for i,j in pairs])
    names = ['full','removed','copy']
    def eye(i, removed):
        error = 1. + (i < 5) * int(removed)
        image = (4, error, error**2/4, .9)
        detail = dict(pixels=4, error_ss=4*error**2, residual_target_ss=16.,
                      highpass_error_ss=1., gradient_error_abs=2., edges=4)
        clinical = [1] + [0]*5 + [error, error**2, error**2, 1, error, 1, error, 0, 0]
        return pack_eye(image, detail, clinical)
    rows = np.array([[eye(i, k=='removed') for k in names] for i in patients])
    folds = [(patients, rows, pairs, wins)] * 3
    controls = dict(removed=('full','SIA_MAE'), copy=('full','adjusted_accuracy'))
    result = summarize(folds, names, controls, draws=600)
    assert result['patients'] == 40 and result['primary_count'] == 2
    assert result['effects']['copy']['primary_adjusted'] == [0.,0.]
    delta = result['effects']['removed']
    assert delta['difference']['MAE'] == [.03125]*3
    np.testing.assert_allclose(delta['difference']['RMSE'], [(np.sqrt(1+3/8)-1)/4]*3)
    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(40,np.full(40,.025),600)
    shift = counts[:,:5].sum(axis=1)/40
    np.testing.assert_allclose(delta['intervals']['SIA_MAE'],np.quantile(shift,[.025,.975]))
    np.testing.assert_allclose(delta['primary_adjusted'],np.quantile(shift,[.0125,.9875]))
    pair_weight = np.array([counts[:,i]*counts[:,j] for i,j in pairs]).T
    acc = (pair_weight @ wins[:,1])/pair_weight.sum(axis=1) - .5
    np.testing.assert_allclose(delta['intervals']['adjusted_accuracy'], np.quantile(acc,[.025,.975]))
    changed = rows.copy()
    changed[0,1,15] = 0
    with np.testing.assert_raises(ValueError):
        summarize([(patients, changed, pairs, wins), *folds[1:]],names,controls,draws=2)
