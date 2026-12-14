"""Measure how much same-side, cross-patient exchanges change clinical errors."""
from itertools import combinations

import numpy as np

DRAWS, SEED = 2000, 66100
ENDPOINTS = ('magnitude_mae', 'vector_mse', 'axis_stable', 'axis_nonzero')


def errors(q, y):
    """Physical full-cylinder double-angle vectors. Retain undefined predictions."""
    p, t = np.asarray(q, dtype=float), np.asarray(y, dtype=float)
    if p.shape != t.shape or p.ndim != 2 or p.shape[1]!=2 or not np.isfinite([p,t]).all():
        raise ValueError('Expected aligned finite two-dimensional clinical predictions')
    r, s = np.linalg.norm(p,axis=1), np.linalg.norm(t,axis=1)
    dot = np.sum(p*t,axis=1)
    cross = p[:,0]*t[:,1] - p[:,1]*t[:,0]
    angle = .5*np.degrees(np.arctan2(np.abs(cross),dot))
    angle[r <= 1e-8] = 90.
    return np.column_stack((np.abs(r-s),np.sum((p-t)**2,axis=1),angle,angle))


def design(patients, sides, y):
    """Use the same eligible targets on both sides of an exchange."""
    if len(y)!=len(sides) or len(y)!=len(patients) or not set(sides)<={'OD','OS'}:
        raise ValueError('Need one subject and one known eye side per observation')
    pairs = [(i,j) for i,j in combinations(range(len(y)),2)
             if sides[i]==sides[j] and patients[i]!=patients[j]]
    if not pairs:
        raise ValueError('No same-side, cross-patient pairs')
    i,j = np.asarray(pairs).T
    size = np.linalg.norm(y,axis=1)
    small = np.minimum(size[i],size[j])
    keep = np.column_stack((np.ones((len(i),2),bool),small>=.1,small>1e-8))
    if not keep.all(axis=1).any():
        raise ValueError('No stable axis pairs')
    return i,j,keep


def contrast(q, y, edges):
    i,j,keep = edges
    point = errors(q,y)
    own = .5*(point[i]+point[j])
    swapped = .5*(errors(q[i],y[j])+errors(q[j],y[i]))
    return own,swapped,keep


def summaries(folds, names):
    """Resample whole patients across three folds. Repetitions never generate self-pairs."""
    if len(folds)!=3 or len(set(names))!=len(names) or not names:
        raise ValueError('Expected three folds and distinct model names')
    ids = sorted({p for patients,*_ in folds for p in patients})
    index = {p:k for k,p in enumerate(ids)}
    n = len(ids)
    freq = np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=DRAWS)
    own, other, draws, coverage = [],[],[],[]
    for patients,sides,truth,outputs in folds:
        if set(names)!=set(outputs):
            raise ValueError('All folds require the same panel')
        edges = i,j,keep = design(patients,sides,truth)
        idx = np.array([index[p] for p in patients])
        multiplicity = (freq[:,idx[i]]*freq[:,idx[j]]).astype(float)
        denom = multiplicity @ keep
        if np.any(denom==0):
            raise ValueError('Patient draw lacks eligible pairs')
        items = [contrast(outputs[name],truth,edges) for name in names]
        a,b = [np.stack([row[k] for row in items],axis=1) for k in (0,1)]
        w = keep[:,None,:]
        own.append((a*w).sum(axis=0)/w.sum(axis=0))
        other.append((b*w).sum(axis=0)/w.sum(axis=0))
        differences = ((b-a)*w).reshape(len(i),-1)
        draws.append((multiplicity @ differences).reshape(DRAWS,len(names),-1)/denom[:,None,:])
        coverage.append(keep.sum(axis=0).tolist())
    own,other = np.stack(own),np.stack(other)
    draws = np.stack(draws).mean(axis=0)
    out={}
    for j,name in enumerate(names):
        row={}
        for k,key in enumerate(ENDPOINTS):
            a,b = own[:,j,k],other[:,j,k]
            delta=b-a
            lo,hi=np.quantile(draws[:,j,k],[.025,.975])
            row[key]=dict(matched=a.tolist(),exchanged=b.tolist(),folds=delta.tolist(),
                          gain=float(delta.mean()),sd=float(delta.std()),positive=int((delta>0).sum()),
                          ci95=[float(lo),float(hi)])
        out[name]=row
    return dict(patients=n,seed=SEED,draws=DRAWS,coverage=coverage,metrics=out)
