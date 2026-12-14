"""Checks for the symmetry, numerical fit and training path of the aperture correction."""

import numpy as np
import torch

from test_split_kernel import exercise_kernel_step, quadrature, moments
from model.aperture_moments import ApertureMoments


def geometry():
    y, x = np.mgrid[64:-64:-1, -64:64]
    q = (x*x + y*y) / 45.**2
    unit = (x + 1j*y) / np.maximum(np.hypot(x,y), 1.)
    support = (q <= 1.) & ((x < 0) | (y > 11) | (q < .23))
    return q, unit, support


def test_radial_leakage_and_complete_disc():
    q, u, keep = geometry()
    grid = quadrature()
    correction = ApertureMoments(grid)
    clinical = torch.arange(4)[None]
    radial = 1. + .5*q - .17*q**2
    mixed = radial + .12*u.real - .03*(u**2).imag + .11*(u**3).real
    for values, valid in [(radial,keep),(mixed,q<=1.),(mixed,keep)]:
        image = torch.tensor(np.where(valid, values, np.nan))[None,None]
        mask = torch.tensor(valid)[None,None]
        a = moments(image,mask,clinical,grid)
        b = moments(image,mask,clinical,grid,correction)
        assert torch.isfinite(b).all()
        torch.testing.assert_close(b[:, :19],a[:, :19],atol=0,rtol=0)
        ra, rb = a[:, 19:].view(3,5), b[:, 19:].view(3,5)
        torch.testing.assert_close(ra[:, 0],rb[:, 0],atol=0,rtol=0)
        if values is radial:
            assert ra[:, 1:].abs().max() > 1e-3
            assert rb[:, 1:].abs().max() < 1e-6
        elif valid is not keep:
            torch.testing.assert_close(a,b,rtol=0,atol=1e-11)
    assert torch.equal(correction(image,torch.zeros_like(mask)),torch.zeros(1,3,4,dtype=grid.dtype))


def test_irregular_aperture_matches_augmented_least_squares():
    q, u, keep = geometry()
    power = np.sin(q + u.real) + .25*(u**2).imag + 41.
    grid = quadrature()
    corrected = ApertureMoments(grid)(torch.from_numpy(power)[None,None],torch.from_numpy(keep)[None,None])
    angles = np.column_stack([v.ravel() for v in (u.real,u.imag,(u**2).real,(u**2).imag)])
    radial = np.column_stack([v.ravel() for v in (np.ones_like(q),q,q*q)])
    expect = []
    for weights in grid.view(3,5,-1).numpy()[:,0]:
        ok = weights>0
        basis, _ = np.linalg.qr(radial[ok] * np.sqrt(weights[ok,None]))
        angular = angles[ok]
        design = np.column_stack([basis,angular*np.sqrt(weights[ok,None])])
        observed = keep.ravel()[ok]
        penalty = np.diag(np.sqrt([0,1e-7,1e-7,.05,.05,.05,.05]))
        target = power.ravel()[ok] * np.sqrt(weights[ok])
        beta = np.linalg.lstsq(np.vstack([design[observed],penalty]),
                               np.r_[target[observed],np.zeros(7)],rcond=None)[0]
        full = (angular.T*weights[ok]) @ angular
        expect.append((full + .05*np.eye(4)) @ beta[-4:])
    np.testing.assert_allclose(corrected[0],expect,atol=5e-11,rtol=0)


def test_aperture_support_and_saved_predictions(tmp_path):
    exercise_kernel_step(tmp_path,joint_reweight=False,aperture=True)
