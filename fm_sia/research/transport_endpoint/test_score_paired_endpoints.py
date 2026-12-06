import math

import numpy as np

from score_paired_endpoints import paired_summary


def test_pooled_ratios_and_patient_weights_are_shared_across_folds():
    folds = [
        ([0,0,1],np.array([[1,2,1,4,5,1,7,6],[9,8,2,3,7,2,5,6],[25,5,4,11,8,2,5,7]],dtype=float)),
        ([0,2],np.array([[3,13,1,2,5,2,8,9],[15,2,6,10,9,3,5,6]],dtype=float)),
        ([1,2],np.array([[16,5,2,8,6,1,3,9],[5,12,3,4,7,3,5,8]],dtype=float)),
    ]
    result, arms = paired_summary(folds)
    # Unequal reference energy makes the pooled ratio different from the eye-wise mean.
    assert math.isclose(arms[0]['transport']['residual_skill'], 1 - 7/35)
    wrong = np.mean(1 - folds[0][1][:,2] / folds[0][1][:,0])
    assert not math.isclose(arms[0]['transport']['residual_skill'],wrong)

    def direct(weights, column):
        skill, highpass = [], []
        for groups, rows in folds:
            ref,pixels,transport,linear,additive,h_transport,h_linear,h_additive = np.sum(
                np.array([rows[i]*weights[group] for i,group in enumerate(groups)]),axis=0)
            if not pixels:
                return None
            baseline,h_base = (linear,h_linear) if column == 'linear' else (additive,h_additive)
            skill.append((baseline-transport)/ref)
            highpass.append(math.sqrt(h_transport/pixels)-math.sqrt(h_base/pixels))
        return np.mean(skill),np.mean(highpass)

    # Generate one multiplicity for each entire patient, then use it for both eyes
    # and all of that patient's appearances. Compute each estimator directly.
    weights = np.random.default_rng(2026).multinomial(3,[1/3]*3,size=2000)
    for control in ('linear','additive'):
        draws = np.array([row for w in weights if (row := direct(w,control)) is not None])
        output = result['comparisons'][f'transport_minus_{control}']
        for j,endpoint in enumerate(('residual_skill','highpass_rmse_D')):
            metric = output['endpoints'][endpoint]
            np.testing.assert_allclose(metric['mean_difference'],direct([1,1,1],control)[j],atol=1e-14)
            np.testing.assert_allclose(metric['ci95'],np.quantile(draws[:,j],[.025,.975]),atol=1e-14)
            assert metric['valid_draws'] == len(draws) < 2000 and metric['favorable_folds'] == 3
        assert output['supports_transport']
