"""Patient deletion, inverse CDF and matched-radius control checks for iteration 099."""
import numpy as np
import torch

from test_split_kernel import exercise_kernel_step, patient_references, polar, solve_pair
from model.radius_cdf import BINS, cumulative_targets, conditional_median, rearranged_cdf


def test_monotone_rearrangement_matches_inverse_and_gradient():
    torch.set_num_threads(1)
    grid = np.arange(33) / 32
    raw = np.random.default_rng(99).normal(.5, .5, size=(18,31))
    x = torch.tensor(raw, requires_grad=True)
    ordered = rearranged_cdf(x)
    assert ordered.shape==(18,33) and (ordered.diff(dim=1)>0).all()
    shifted = np.sort(np.clip(raw,0.,1.),axis=1)
    expected = (31.*shifted + grid[None,1:-1])/32
    np.testing.assert_allclose(ordered[:,1:-1].detach(),expected)
    expected_u = np.array([np.interp(.5,np.r_[0.,row,1.],grid) for row in expected])
    np.testing.assert_allclose(conditional_median(x).detach(), expected_u/(1.-expected_u),atol=1.e-12)
    point = torch.tensor([[.07 + .88*(j/32)**2 for j in range(1,32)]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(conditional_median,(point,))
    tails = torch.tensor([[-1.]*31,[2.]*31],dtype=torch.float64)
    medians = conditional_median(tails)
    assert medians.isfinite().all() and medians[0]>1.>medians[1]>0.


def test_leave_patient_out_probabilities_match_direct_ridge():
    rng = np.random.default_rng(3)
    features = tuple(torch.tensor(rng.normal(size=(24,d)),requires_grad=True) for d in (19,34))
    ids = [j//2 for j in range(24)]
    truth = torch.tensor(rng.normal(size=(24,2))*.4)
    truth[2] *= .01
    ref = torch.tensor(np.stack(patient_references(ids,truth)))
    fitted = solve_pair(features,truth,ref,radius_cdf=True)
    point = solve_pair(features,truth,ref)
    torch.testing.assert_close(fitted[1],point[1],atol=0,rtol=0)
    mag = np.linalg.norm(truth.numpy(),axis=1,keepdims=True)
    target = np.clip(np.arange(1,BINS)+.5-32*mag/(1+mag),0.,1.)
    np.testing.assert_allclose(cumulative_targets(truth.norm(dim=1,keepdim=True)),target,atol=1e-12)
    x = features[0].detach().numpy()[2:]
    y = target[2:]
    center = x.mean(0)
    design = np.vstack((x-center,np.sqrt(.2*len(x))*np.eye(x.shape[1])))
    rhs = np.vstack((y-y.mean(0),np.zeros((19,31))))
    slope = np.linalg.lstsq(design,rhs,rcond=None)[0]
    beta = np.vstack([y.mean(0)-center@slope,slope])
    np.testing.assert_allclose(fitted[0][0].detach(),beta,atol=1e-12,rtol=0)
    other = truth.clone()
    other[:2] = 70.
    new = torch.tensor(np.stack(patient_references(ids,other)))
    altered = solve_pair(features,other,new,radius_cdf=True)
    for a,b in zip(altered,fitted):
        torch.testing.assert_close(a[:2],b[:2],rtol=0,atol=0)
    _, pred, angle = polar(features,fitted,radius_cdf=True)
    torch.testing.assert_close(angle,polar(features,point)[2])
    pred[0].backward()
    gradient = features[0].grad
    assert torch.isfinite(gradient).all() and gradient[1].abs().sum()==0 and gradient[2:].abs().sum()>0


def test_magnitude_distribution_and_frozen_scalar_control(tmp_path):
    exercise_kernel_step(tmp_path,joint_reweight=False,radius_cdf=True)
