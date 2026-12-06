"""Finite high-pass and clinical projections, with analytic Gaussian scores."""

from math import gamma, pi, sqrt

import numpy as np
from scipy.ndimage import binary_erosion, correlate
from scipy.special import ndtr


ARMS = ('point', 'pooled', 'conditional', 'conditional_independent')
STENCIL = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
HIGH_PASS = np.array([[0., -.25, 0.], [-.25, 1., -.25], [0., -.25, 0.]])


def high_pass(field, mask):
    supported = binary_erosion(mask, structure=STENCIL, border_value=0)
    return correlate(np.where(mask, field, 0.), HIGH_PASS, mode='constant'), supported


def texture_score(pre, known):
    signal, supported = high_pass(pre, known)
    return float(np.sqrt(np.square(signal[supported]).mean())) if supported.any() else None


def edge_geometry(config):
    sites = range(config['edge_grid_first_index'], config['edge_grid_stop_exclusive'], config['edge_grid_step'])
    origin = np.array([(i, j) for i in sites for j in sites])
    return {lag:(np.tile(origin, (2, 1)), np.concatenate((origin + [lag,0], origin + [0,lag])))
            for lag in config['edge_lag_pixels']}


def ring_geometry(config):
    offsets = []
    for cardinal, diagonal in config['ring_integer_radii']:
        offsets.extend(((cardinal,0),(-cardinal,0),(0,cardinal),(0,-cardinal)))
        offsets.extend((i,j) for i in (-diagonal,diagonal) for j in (-diagonal,diagonal))
    y, x = np.array(offsets).T
    theta = np.arctan2(-y,x)
    basis = np.column_stack((np.cos(2 * theta),np.sin(2 * theta)))
    center = config['crop_vertex_index']
    return (y + center,x + center), basis


def observed_features(pre, post, known, observed, baseline, edge_pairs, ring, config):
    common = known & observed
    residual, available = high_pass(post - pre - baseline, common)
    pre_stencil = binary_erosion(known, structure=STENCIL, border_value=0)
    edges = {}
    for lag,(first,last) in edge_pairs.items():
        a,b = tuple(first.T),tuple(last.T)
        potential = pre_stencil[a] & pre_stencil[b]
        valid = potential & available[a] & available[b]
        edges[lag] = dict(possible=int(potential.sum()), pairs=np.column_stack((residual[a][valid],residual[b][valid])))

    indices,basis = ring
    present = pre_stencil[indices]
    restricted = tuple(coords[present] for coords in indices)
    design = basis[present]
    moment = None
    qualified = False
    if len(design) >= config['minimum_ring_anchors']:
        design = design - design.mean(0)
        gram = design.T @ design
        ratio = np.linalg.eigvalsh(gram)[0] / max(np.trace(gram),np.finfo(float).tiny)
        qualified = bool(ratio >= config['ring_gram_min_eigen_fraction'])
        if qualified and available[restricted].all():
            moment = np.linalg.solve(gram, design.T @ residual[restricted])
    return edges, moment, int(present.sum()), qualified


def patient_mean(records):
    totals = {}
    for patient,value in records:
        totals.setdefault(patient,[]).append(value)
    if not totals:
        raise ValueError('No eligible training patients for the requested covariance moment')
    return np.mean([np.mean(values,axis=0) for values in totals.values()],axis=0),len(totals)


def within_spread(pairs):
    return np.array([np.mean(pairs[:,0]**2),np.mean(pairs[:,1]**2),np.mean(pairs[:,0]*pairs[:,1])])


def empirical_rho(second, cap):
    denominator = sqrt(max(0.,second[0]*second[1]))
    return float(np.clip(second[2]/denominator,-cap,cap)) if denominator else 0.


def stabilize(matrix, config):
    eigen,vectors = np.linalg.eigh(matrix)
    floor = max(config['absolute_variance_floor_D2'], config['covariance_eigen_floor_fraction']*np.trace(matrix)/2)
    eigen = np.maximum(eigen, floor)
    return tuple((vectors*eigen**power)@vectors.T for power in (1., .5, -.5))


def cap_cross(matrix, limit):
    left,singular,right = np.linalg.svd(matrix, full_matrices=False)
    return (left*np.minimum(singular,limit))@right


def fit_covariance(rows, config):
    textures = {}
    for row in rows:
        if row['texture'] is not None:
            textures.setdefault(row['patient'],[]).append(row['texture'])
    if not textures:
        raise ValueError('No PRE texture in the covariance-training patients')
    cut = float(np.median([np.mean(values) for values in textures.values()]))
    strata = {name:[r for r in rows if texture_stratum(r['texture'],cut) == name] for name in ('low','high')}
    minimum = config['minimum_stratum_patients']
    pseudo = config['shrinkage_pseudo_patients']
    cap = config['edge_correlation_limit']
    covariance = {}
    for lag in config['edge_lag_pixels']:
        def moments(eyes):
            return [(eye['patient'],within_spread(eye['edges'][lag]['pairs'])) for eye in eyes
                    if len(eye['edges'][lag]['pairs'])]
        pool,n_pool = patient_mean(moments(rows))
        var = max(config['absolute_variance_floor_D2'],float(np.mean(pool[:2])))
        rho = empirical_rho(pool,cap)
        fit = dict(variance_D2=var, pooled=rho, pooled_patients=n_pool, conditional={})
        for label, subset in strata.items():
            eligible = moments(subset)
            n = len({patient for patient,_ in eligible})
            learned = (n*empirical_rho(patient_mean(eligible)[0],cap)+pseudo*rho)/(n+pseudo) if n >= minimum else rho
            fit['conditional'][label] = dict(rho=learned,patients=n,fallback_to_pooled=n < minimum)
        covariance[lag] = fit

    q,q_sqrt,q_whiten = stabilize(patient_mean([(r['patient'],np.outer(r['q'],r['q'])) for r in rows])[0],config)
    g,g_sqrt,g_whiten = stabilize(patient_mean([(r['patient'],np.outer(r['g'],r['g'])) for r in rows if r['g'] is not None])[0],config)
    # Use the same stabilized marginals in every arm. Shrink and cap only their whitened cross block.
    def cross_rows(eyes):
        return [(r['patient'],np.outer(g_whiten@r['g'],q_whiten@r['q'])) for r in eyes if r['g'] is not None]
    raw_cross,n_pool_cross = patient_mean(cross_rows(rows))
    limit = config['cross_operator_norm_limit']
    pooled = cap_cross(raw_cross,limit)
    conditional = {}
    for label, subset in strata.items():
        eligible = cross_rows(subset)
        n = len({patient for patient,_ in eligible})
        value = (n*patient_mean(eligible)[0]+pseudo*pooled)/(n+pseudo) if n >= minimum else pooled
        conditional[label] = dict(matrix=cap_cross(value,limit).tolist(),patients=n,fallback_to_pooled=n < minimum)
    return dict(texture_cut_D=cut,
                texture_counts={key:dict(eyes=len(eyes),patients=len({r['patient'] for r in eyes})) for key,eyes in strata.items()},
                texture_unavailable_eyes=sum(r['texture'] is None for r in rows), edges=covariance,
                g_marginal_D2=g.tolist(), q_marginal_D2=q.tolist(), g_sqrt=g_sqrt.tolist(),q_sqrt=q_sqrt.tolist(),
                cross_whitened=dict(pooled=pooled.tolist(), pooled_patients=n_pool_cross, conditional=conditional))


def texture_stratum(value, cut):
    return 'missing' if value is None else 'low' if value < cut else 'high'


def gaussian_crps(y, sd):
    y,sd = np.asarray(y,dtype=float),np.asarray(sd,dtype=float)
    z = np.divide(y,sd,out=np.zeros_like(y),where=sd!=0)
    value = y*(2*ndtr(z)-1)+sd*(sqrt(2/pi)*np.exp(-z*z/2)-1/sqrt(pi))
    return np.where(sd>0,value,abs(y))


def edge_scores(edges, fit, stratum, config):
    scores = {}
    exponent = config['variogram_power']
    normal_moment = 2**(exponent/2) * gamma((exponent+1)/2) / sqrt(pi)
    for lag,geometry in edges.items():
        pairs = geometry['pairs']
        if not len(pairs):
            scores[lag] = dict.fromkeys(ARMS)
            continue
        f = fit['edges'][lag]
        pooled = f['pooled']
        conditional = f['conditional'].get(stratum,dict(rho=pooled))['rho']
        observation = abs(pairs[:,0]-pairs[:,1])**exponent
        rho = dict(pooled=pooled,conditional=conditional,conditional_independent=conditional)
        scores[lag] = {'point':float(np.square(observation).mean())}
        for arm,correlation in rho.items():
            increment_moment = normal_moment*(2*f['variance_D2']*(1-correlation))**(exponent/2)
            scores[lag][arm] = float(np.square(observation-increment_moment).mean())
    return scores


def contrast_scores(g, q, fit, stratum):
    if g is None:
        return {arm:dict.fromkeys(('plus','minus','mean')) for arm in ARMS}
    g_sd = np.sqrt(np.diag(fit['g_marginal_D2']))
    q_sd = np.sqrt(np.diag(fit['q_marginal_D2']))
    g_inv, q_inv = g/g_sd, q/q_sd
    physical_g, physical_q = np.asarray(fit['g_sqrt']),np.asarray(fit['q_sqrt'])
    pool = fit['cross_whitened']['pooled']
    conditioned = fit['cross_whitened']['conditional'].get(stratum,dict(matrix=pool))['matrix']
    correlations = dict(pooled=pool,conditional=conditioned,conditional_independent=np.zeros((2,2)))
    result = {}
    for arm in ARMS:
        if arm == 'point':
            plus_sd,minus_sd = np.zeros(2),np.zeros(2)
        else:
            cross = physical_g@np.asarray(correlations[arm])@physical_q.T
            corr = np.diag(cross)/(g_sd*q_sd)
            plus_sd = np.sqrt(np.maximum(0.,1+corr))
            minus_sd = np.sqrt(np.maximum(0.,1-corr))
        plus = float(gaussian_crps((g_inv+q_inv)/sqrt(2),plus_sd).mean())
        minus = float(gaussian_crps((g_inv-q_inv)/sqrt(2),minus_sd).mean())
        result[arm] = dict(plus=plus,minus=minus,mean=.5*(plus+minus))
    return result


def fair_score(samples, truth):
    samples = np.asarray(samples).reshape((len(samples),-1))
    norm = lambda vector: np.linalg.norm(vector,axis=-1)
    first = norm(samples-truth).mean()
    left,right = np.triu_indices(len(samples),1)
    return float(first - .5*norm(samples[left]-samples[right]).mean())


def direction(values, threshold):
    length = np.linalg.norm(values,axis=-1,keepdims=True)
    return np.divide(values,length,out=np.zeros_like(values),where=length>=threshold)


def sia_probability_scores(q, center, fit, config, fold, row_index):
    n = config['sia_ensemble_members']
    wild = np.random.default_rng(np.random.SeedSequence([config['sia_ensemble_seed'],fold,row_index]))
    draws = wild.standard_normal((n,2))@np.asarray(fit['q_sqrt']).T+center
    threshold = config['axis_stable_D']
    outcome = float(np.linalg.norm(q))
    result = {}
    for mode,samples in [('point',np.broadcast_to(center,(n,2))),('shared_random_marginal',draws)]:
        magnitudes = np.linalg.norm(samples,axis=1)
        lo,hi = np.quantile(magnitudes,(.1,.9))
        stable = (magnitudes>=threshold).astype(float)
        stable_truth = float(outcome>=threshold)
        result[mode] = dict(vector_energy_D=fair_score(samples,q),magnitude_crps_D=fair_score(magnitudes,outcome),
                            direction_energy=fair_score(direction(samples,threshold),direction(q,threshold)),
                            stable_event_brier=fair_score(stable,stable_truth),
                            magnitude_coverage_80=float(lo<=outcome<=hi),magnitude_width_80_D=float(hi-lo))
    return result
