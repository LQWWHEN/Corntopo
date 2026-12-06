"""Analytic radial and two-cycle power-change templates on a native grid."""

from dataclasses import dataclass

import numpy as np


ARMS = ('pre_plus_mean','lab_template','pre_axis_template','centered_pre_axis')


@dataclass(frozen=True)
class Grid:
    shape: tuple
    radial: np.ndarray
    two_cycle: np.ndarray

    @property
    def size(self):
        return self.radial.shape[-1]

    @property
    def lab(self):
        return np.concatenate((self.radial,self.two_cycle),axis=1)


def make_grid(shape, vertex, spacing_mm, knots_mm):
    rows,columns = np.indices(shape)
    x = (columns-vertex[1])*spacing_mm
    y = (vertex[0]-rows)*spacing_mm
    radius = np.hypot(x,y).ravel()
    knots = np.asarray(knots_mm,dtype=float)
    if len(knots)<2 or knots[0]!=0 or (np.diff(knots)<=0).any() or radius.max()>knots[-1]:
        raise ValueError('Radial knots must be ordered and span the native grid')
    index = np.clip(np.searchsorted(knots,radius,side='right')-1,0,len(knots)-2)
    fraction = (radius-knots[index])/(knots[index+1]-knots[index])
    radial = np.zeros((len(radius),len(knots)))
    sample = np.arange(len(radius))
    radial[sample,index],radial[sample,index+1] = 1-fraction,fraction
    angle = np.arctan2(y,x).ravel()
    envelope = np.minimum((radius/knots[1])**2,1.)
    harmonic = radial * envelope[:,None]
    return Grid(shape,radial,np.concatenate((harmonic*np.cos(2*angle[:,None]),
                                             harmonic*np.sin(2*angle[:,None])),axis=1))


def preoperative_unit(magnitude_D, flat_axis_deg, threshold_D):
    if not np.isfinite(magnitude_D) or magnitude_D < 0:
        raise ValueError('Preoperative astigmatism amplitude must be finite and nonnegative')
    if magnitude_D < threshold_D or not np.isfinite(flat_axis_deg):
        return None
    angle = np.deg2rad(2*(flat_axis_deg%180))
    return np.array([np.cos(angle),np.sin(angle)])


def harmonic_rotation(unit, width):
    c,s = (0.,0.) if unit is None else unit
    identity = np.eye(width)
    return np.block([[c*identity,-s*identity],[s*identity,c*identity]])


def template_rotation(unit, width):
    block = np.zeros((3*width,3*width))
    block[:width,:width] = np.eye(width)
    block[width:,width:] = harmonic_rotation(unit,width)
    return block


def varying_harmonic(two_cycle, unit_per_pixel):
    cosines,sines = np.split(two_cycle,2,axis=1)
    c,s = np.moveaxis(unit_per_pixel,-1,0)
    return np.concatenate((c[:,None]*cosines+s[:,None]*sines,c[:,None]*sines-s[:,None]*cosines),axis=1)


def penalty_fit(normal, rhs, count, ridge):
    if count<=0 or ridge<=0:
        raise ValueError('Need fitted pixels and a positive fixed ridge')
    return np.linalg.solve(normal/count+ridge*np.eye(len(rhs)),rhs/count)


def q_frames(q, unit):
    c,s = unit
    return np.array([c*q[0]+s*q[1],c*q[1]-s*q[0]])


def world_q(local, unit):
    c,s = unit
    return np.array([c*local[0]-s*local[1],s*local[0]+c*local[1]])


def fit_templates(pairs, grid, ridge, rank_relative_floor=1e-10):
    """Consume native flat maps, validity, PRE unit and physical SIA once per training eye."""
    lab = grid.lab
    width, pixels = grid.size,len(lab)
    normal = {arm:np.zeros((3*width,3*width)) for arm in ('lab_template','pre_axis_template')}
    rhs = {arm:np.zeros(3*width) for arm in normal}
    strong_normal = {arm:np.zeros_like(matrix) for arm,matrix in normal.items()}
    strong_rhs = {arm:np.zeros_like(target) for arm,target in rhs.items()}
    harmonic_normal = np.zeros((2*width,2*width))
    harmonic_rhs = np.zeros(2*width)
    delta_sum,delta_count = np.zeros(pixels),np.zeros(pixels,dtype=np.int64)
    strong_delta,strong_count = np.zeros(pixels),np.zeros(pixels,dtype=np.int64)
    strong_direction = np.zeros((pixels,2))
    strong_q,relative_q,weak_q = np.zeros(2),np.zeros(2),np.zeros(2)
    strong_n,weak_n = 0,0
    delta_sse,strong_sse = 0.,0.
    lo,hi = np.inf,-np.inf
    for p,known,y,observed,unit,q in pairs:
        common = known & observed
        if not common.any():
            raise ValueError('Empty training common support')
        lo,hi = min(lo,p[known].min(),y[observed].min()),max(hi,p[known].max(),y[observed].max())
        design = lab[common]
        delta = y[common]-p[common]
        gram = design.T@design
        target = design.T@delta
        unit_lab = None if unit is None else np.array([1.,0.])
        for name,direction in (('lab_template',unit_lab),('pre_axis_template',unit)):
            transform = template_rotation(direction,width)
            arm_normal,arm_rhs = transform.T@gram@transform,transform.T@target
            normal[name] += arm_normal
            rhs[name] += arm_rhs
            if unit is not None:
                strong_normal[name] += arm_normal
                strong_rhs[name] += arm_rhs
        energy = float(delta@delta)
        delta_sse += energy
        delta_sum[common] += delta
        delta_count[common] += 1
        if unit is None:
            weak_n += 1
            weak_q += q
        else:
            strong_sse += energy
            transform = harmonic_rotation(unit,width)
            harmonic_normal += transform.T@gram[width:,width:]@transform
            harmonic_rhs += transform.T@target[width:]
            strong_delta[common] += delta
            strong_count[common] += 1
            strong_direction[common] += unit
            strong_q += q
            relative_q += q_frames(q,unit)
            strong_n += 1
    if not strong_n or not np.isfinite([lo,hi]).all() or hi<=lo:
        raise ValueError('Fitting requires stable PRE axes and a positive shared image scale')
    scale = hi-lo
    mean_direction = strong_direction/np.maximum(strong_count[:,None],1)
    mean_design = varying_harmonic(grid.two_cycle,mean_direction)
    centered_gram = harmonic_normal-mean_design.T@(strong_count[:,None]*mean_design)
    centered_rhs = harmonic_rhs-mean_design.T@strong_delta
    # Centering eliminates any fixed per-pixel mean map from this training normal equation.
    design_sum = varying_harmonic(grid.two_cycle,strong_direction)-strong_count[:,None]*mean_design
    coefficients = {arm:penalty_fit(gram,rhs[arm],int(delta_count.sum()),ridge) for arm,gram in normal.items()}
    coefficients['centered_pre_axis'] = penalty_fit(centered_gram,centered_rhs,int(strong_count.sum()),ridge)
    centered_coeff = coefficients['centered_pre_axis']
    mean_change = (delta_sum/(np.maximum(delta_count,1)*scale)).astype(np.float32).astype(np.float64)*scale
    atlas_audit = {}
    n_strong = int(strong_count.sum())
    for name,gram in strong_normal.items():
        eigen = np.maximum(0.,np.linalg.eigvalsh(gram))
        beta = coefficients[name]
        atlas_audit[name] = dict(nominal_coefficients=len(beta),strong_design_numeric_rank=int((eigen>rank_relative_floor*eigen[-1]).sum()),
                                 strong_effective_degrees_at_training_ridge=float(np.sum(eigen/(eigen+ridge*delta_count.sum()))),
                                 strong_fit_SSE_D2=float(strong_sse-2*beta@strong_rhs[name]+beta@gram@beta))
    base_energy = delta_sse-2*float(mean_change@delta_sum)+float(np.square(mean_change)@delta_count)
    strong_base = strong_sse-2*float(mean_change@strong_delta)+float(np.square(mean_change)@strong_count)
    add_energy = float(centered_coeff@centered_gram@centered_coeff-2*centered_coeff@centered_rhs)
    atlas_audit['centered_pre_axis'] = dict(max_abs_centered_feature_sum=float(np.abs(design_sum).max()),
                                          max_abs_centered_change_sum_D=float(np.abs(design_sum@centered_coeff).max()),
                                          training_base_SSE_D2=base_energy,training_corrected_SSE_D2=base_energy+add_energy,
                                          training_strong_base_SSE_D2=strong_base,
                                          training_strong_corrected_SSE_D2=strong_base+add_energy,
                                          nominal_coefficients=2*width)
    global_q = (strong_q+weak_q)/(strong_n+weak_n)
    return dict(minimum_D=float(lo),maximum_D=float(hi),scale_D=float(scale),
                mean_change_D=mean_change,
                mean_direction=mean_direction,centered_support=strong_count>0,coefficients=coefficients,
                q_centers=dict(global_mean=global_q, lab_strong=strong_q/strong_n,relative_strong=relative_q/strong_n,
                               weak=weak_q/weak_n if weak_n else global_q),
                fit_counts=dict(strong_eyes=strong_n,weak_eyes=weak_n,pairs_pixels=int(delta_count.sum()),
                                strong_pairs_pixels=n_strong,strong_pixel_support=int((strong_count>0).sum())),
                fit_audit=atlas_audit)


def predict_change(grid, material, unit):
    coeff = material['coefficients']
    first = np.asarray(material['mean_change_D'])
    design = grid.lab
    lab = design@(template_rotation(None if unit is None else np.array([1.,0.]),grid.size)@coeff['lab_template'])
    axis = design@(template_rotation(unit,grid.size)@coeff['pre_axis_template'])
    correction = np.zeros_like(first)
    if unit is not None:
        directions = unit-np.asarray(material['mean_direction'])
        correction = varying_harmonic(grid.two_cycle,directions)@coeff['centered_pre_axis']
        correction = np.where(material['centered_support'],correction,0.)
    return dict(pre_plus_mean=first,lab_template=lab,pre_axis_template=axis,centered_pre_axis=first+correction)


def predict_sia(material, unit):
    q = material['q_centers']
    if unit is None:
        lab = axis = np.asarray(q['weak'])
    else:
        lab = np.asarray(q['lab_strong'])
        axis = world_q(q['relative_strong'],unit)
    return dict(pre_plus_mean=np.asarray(q['global_mean']),lab_template=lab,pre_axis_template=axis,centered_pre_axis=axis)
