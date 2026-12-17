"""Synthetic checks for clinical periodicity, masks, paired statistics and common targets."""
import numpy as np
from compare import (DISK, STABLE, NONZERO, clinical_values, fold_clinical,
                     image_values, fold_image, evidence, freeze_domain, patient_draws, regions)


def test_axes():
    q = np.array([[0.,0.],[1.,0.],[0.,-1.],[0.,1.]])
    true = np.array([[1.,0.],[0.,0.],[.05,0.],[0.,1.]])
    total = clinical_values(q,true,np.linalg.norm(q,axis=1)).sum(0)
    scores = fold_clinical(total)
    assert scores[STABLE] == 45. and scores[NONZERO] == 45.
    assert total[4] == 2 and total[6] == 3
    t = np.deg2rad([2.,358.])
    rows = np.column_stack([np.cos(t),np.sin(t)])
    np.testing.assert_allclose(fold_clinical(clinical_values(rows,rows[::-1],np.ones(2)).sum(0))[STABLE], 2.)


def test_support_and_paired_analysis():
    target = np.stack([np.where(DISK, 44., np.nan)]*3)
    historical = target.copy()
    historical[:, :35] = np.nan
    historical -= 1.
    pre=np.isfinite(historical)
    post=np.isfinite(target)
    post[0,:,60:66]=False
    masks = regions(pre,post)
    assert not (masks["filled_post"] & masks["observed_post"]).any()
    np.testing.assert_array_equal(masks["original_pair"]|masks["any_fill"], masks["full_disk"])
    old = freeze_domain(historical,pre)
    new = target-.5
    values = image_values(old, target, masks, 30., 20.)
    observed=fold_image(values["full_disk"].sum(0),20.)
    np.testing.assert_allclose([observed["MAE_raw"],observed["RMSE"],observed["PSNR"]],
                               [1.,.05,20*np.log10(20.)],atol=2e-6)
    a = image_values(new,target,masks,30.,20.)
    q = np.tile([[1.,0.]],(3,1))
    a["clinical"] = values["clinical"] = clinical_values(q,q,np.ones(3))
    groups = [[0,0,1],[1,0,0],[0,1,1]]
    weights = patient_draws(groups,64)
    np.testing.assert_equal(weights[0][:,0], weights[0][:,1])
    np.testing.assert_equal(weights[1][:,0], weights[2][:,1])
    folds = [dict(groups=g,scale=20.,arms={"new":a,"old":values}) for g in groups]
    tool = evidence(folds, [("new","old")], reps=64)
    effect = tool["difference"]["full_disk"]["new__old"]["MAE_raw"]
    np.testing.assert_allclose([effect["mean"],*effect["ci95"]],-.5,atol=1e-9)
    assert tool["counts"]["full_disk"][0]["pixels"]==3*6361
    assert tool["scores"]["filled_post"]["old"]["SSIM"]["mean"] is None


if __name__ == "__main__":
    test_axes()
    test_support_and_paired_analysis()
    print("PASS masks, matched contrasts, periodic axes and shared patient weights")
