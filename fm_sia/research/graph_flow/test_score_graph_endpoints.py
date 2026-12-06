import math

import numpy as np

from score_graph_endpoints import ENDPOINTS, coverage_summary, eye_terms, paired_endpoints


def test_common_boundary_and_joint_patient_bootstrap():
    shape = (128,128)
    pre, target, mean_change = np.zeros(shape),np.full(shape,2.),np.ones(shape)
    geodesic, flat = target.copy(),target.copy()
    known = np.ones(shape,dtype=bool)
    known[64,64] = False
    common = np.zeros_like(known)
    # The first and last locations are exactly 0.4 mm from the exterior and hole.
    points = ((3,10),(4,10),(64,68))
    for point,g,f in zip(points,(1.,4.,0.),(2.,50.,1.),strict=True):
        common[point] = True
        geodesic[point] -= g
        flat[point] -= f
    edge, edge_cover = eye_terms(pre,target,geodesic,flat,known,common,mean_change)
    assert edge == [3.,17.,2,1.,5.]
    common[:] = False
    common[60,70] = True
    interior, interior_cover = eye_terms(pre,target,geodesic,flat,known,common,mean_change)
    assert interior == [1.,0.,0,0.,0.]
    coverage = coverage_summary([edge_cover,interior_cover])
    assert coverage['whole']['common_pixels'] == 4
    assert coverage['boundary']['common_pixels_min'] == 0 and coverage['boundary']['eyes_without_common_pixels'] == 1
    assert coverage['boundary']['observed_eyes_without_complete_window_pixels'] == 1

    fixtures = [([0,0,1],[[2,1,3,1,4],[8,2,0,0,0],[15,4,1,2,5]]),
                ([0,2],[[4,2,2,1,5],[10,3,0,0,0]]),
                ([1,2],[[5,1,3,2,8],[20,7,2,3,6]])]
    result = paired_endpoints(fixtures,'validation')
    assert paired_endpoints(fixtures,'test').get('mechanism_supported') is None
    assert result['mechanism_supported'] and result['patient_clusters'] == 3

    def direct(weights):
        skills, bands = [], []
        for groups,rows in fixtures:
            ref,sse,pixels,g,f = np.sum([np.asarray(row)*weights[p] for p,row in zip(groups,rows,strict=True)],axis=0)
            skills.append(1-sse/ref if ref else np.nan)
            bands.append(math.sqrt(g/pixels)-math.sqrt(f/pixels) if pixels else np.nan)
        return np.mean(skills),np.mean(bands)

    patient_weights = np.random.default_rng(2026).multinomial(3,[1/3]*3,2000)
    reference = np.asarray([direct(w) for w in patient_weights])
    for column,key in enumerate(ENDPOINTS):
        values = reference[np.isfinite(reference[:,column]),column]
        observed = result['endpoints'][key]
        assert observed['valid_draws'] == len(values) < 2000
        np.testing.assert_allclose(observed['ci95'],np.quantile(values,[.025,.975]),atol=1e-14)
        np.testing.assert_allclose(observed['mean'],direct([1,1,1])[column],atol=1e-14)
    assert result['endpoints'][ENDPOINTS[1]]['valid_draws'] < result['endpoints'][ENDPOINTS[0]]['valid_draws']
