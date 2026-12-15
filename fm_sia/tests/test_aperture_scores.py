from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'cddpm'), str(ROOT/'research/detail_metrics')]
from aperture_scores import ANCHOR, TRIAL, AXIS, sectors, sensitivity, summarize


def test_sector_orientation_and_observation_mask():
    torch.set_num_threads(1)
    keep = sectors()[:, 0]
    assert keep[:, 64, 64].all() and keep[:, 64, 83].all()
    for j, (r,c) in enumerate(((48,80),(48,48),(80,48),(80,80))):
        assert keep[:, r, c].sum() == 3 and not keep[j, r, c]
    y,x = np.mgrid[64:-64:-1,-64:64]
    radius = (x*x+y*y)/45.**2
    clean = np.stack([np.ones_like(radius)*43,42+2*radius+.25*radius**2])
    mask = np.broadcast_to(radius<=1,clean.shape).copy()
    drift = sensitivity(np.where(mask,clean,np.nan), mask)
    for row in drift.values():
        assert row[0] < 1e-9
    assert drift[ANCHOR][1] > 1e-4 and drift[TRIAL][1] < 1e-6


def test_patient_resampling_and_direction_of_gains():
    rng = np.random.default_rng(8)
    folds = []
    for f in range(3):
        t = np.arange(52)*.025+1
        alpha = rng.normal(size=len(t))
        vector = lambda angle: t[:,None]*np.stack([np.cos(angle),np.sin(angle)],axis=1)
        y = vector(alpha)
        ids = [f*40+i//2 for i in range(len(t))]
        folds.append((ids,y,{ANCHOR:vector(alpha+np.pi/3),TRIAL:y},
                     {ANCHOR:np.full(len(t),.04),TRIAL:np.full(len(t),.01)}))
    result = summarize(folds)
    assert result['patients'] == 78 and result['joint']
    np.testing.assert_allclose(result['gains'][AXIS]['ci95'],[30,30])
    np.testing.assert_allclose(result['gains']['shift_D']['folds'],[.03]*3)
    for _, _, pred, _ in folds:
        pred[ANCHOR] = pred[TRIAL]
    result = summarize(folds)
    assert result['supported']['shift_D'] and not result['joint']
