"""Independent discrete reference, prefix gradients and the maintained three-output entry points."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cddpm'))
import train
from case_context import CASE_FIELDS
from model.curvature_flow import PowerStencils
from predict import load_checkpoint, predict_case
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'research'))
from curvature_flow.score import summarize_detail


def test_masked_operator_and_prefix_against_dense_euler():
    torch.set_num_threads(1)
    torch.manual_seed(84)
    grid = PowerStencils().double()
    h, w = 7, 8
    valid = torch.ones(1, 1, h, w, dtype=torch.float64)
    valid[..., 3, 3] = 0
    logits = torch.randn(1, 4, h, w, dtype=torch.float64, requires_grad=True)
    rates = grid.weights(logits, valid, 'local')
    # Explicit valid-line enumeration includes holes along the two-pixel segments.
    indices = torch.arange(h*w).view(h, w)
    gradients, legal = [], torch.zeros_like(logits)
    for k, (dy, dx) in enumerate(((0, 1), (1, 0), (0, 2), (2, 0))):
        for y in range(dy, h-dy):
            for x in range(dx, w-dx):
                if not valid[0, 0, y-dy:y+dy+1, x-dx:x+dx+1].all():
                    continue
                legal[0, k, y, x] = 1
                stencil = torch.zeros(h*w, dtype=torch.float64)
                ids = [indices[y+s*dy, x+s*dx].item() for s in (-1, 0, 1)]
                stencil[ids] = torch.tensor([1., -2., 1.], dtype=torch.float64)
                gradients.append(stencil * logits[0, k, y, x].sigmoid().sqrt())
    matrix = torch.stack(gradients)
    A = matrix.T @ matrix / 32
    torch.testing.assert_close(rates, legal*logits.sigmoid()/32)
    pooled = grid.weights(logits, valid, 'pooled')
    torch.testing.assert_close(pooled.sum((2, 3)), rates.sum((2, 3)))
    assert grid.weights(logits, valid, 'source') is None
    spectrum = torch.linalg.eigvalsh(A)
    assert spectrum.min() > -1e-12 and spectrum.max() <= 2
    plane = indices.double()[None, None] * valid
    torch.testing.assert_close(grid.apply_rate(plane, rates), torch.zeros_like(plane))
    x = torch.randn_like(valid) * valid
    torch.testing.assert_close(grid.apply_rate(x, rates).flatten(), A @ x.flatten())
    euler, velocity = torch.zeros_like(x.flatten()), x.flatten()
    for n in range(1, 101):
        euler = euler + (velocity - A @ euler) / 100
        if n in (1, 2, 19, 100):
            prefix = grid.average_velocity(x, rates, torch.tensor([n]), 100)
            torch.testing.assert_close(prefix.flatten(), 100/n * euler, atol=2e-10, rtol=2e-10)
    torch.testing.assert_close(grid.integrate(x, rates, 100).flatten(), euler)
    a = torch.autograd.grad(prefix.square().sum(), logits, retain_graph=True)[0]
    b = torch.autograd.grad(euler.square().sum(), logits)[0]
    torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-9)
    # x² contributes (.5² * 2)² per horizontal line and zero per vertical line.
    # The rectangular grid with a hole has unequal counts in the two directions.
    quadratic = (.1 * (indices % w).double()).square()[None, None]
    _, detail = grid.error_terms(quadratic, valid)
    counts = legal.sum((-2, -1)).reshape(2, 2)
    expected = .25 * (counts[:, 0] / counts.sum(1)).mean()
    torch.testing.assert_close(detail, expected)


def test_scoring_reuses_patient_clusters_and_counts_incomplete_eyes():
    # Patient a has two perfect local corrections, b has one zero prediction.
    # Eye averaging alone would report 2/3. Equal patient weighting gives 1/2.
    energies = np.zeros((4, 2, 3, 4))
    energies[...,0] = energies[...,3] = 1.
    energies[:2,:,0,1:3] = 1.
    energies[:2,:,0,3] = 0.
    counts = np.array([[5,3],[3,1],[2,1],[0,0]])
    report = summarize_detail([(['a','a','b','c'],energies,counts)]*3)
    assert report['patient_clusters'] == 3 and not report['detail_support']
    for scale in report['scales'].values():
        assert scale['coverage'][0]['excluded_eyes'] == 1
        assert scale['local_minus']['pooled']['folds'] == [.5,.5,.5]
        assert scale['by_arm']['local']['skill']['ci95'] == [0.,1.]


def test_joint_update_and_saved_prediction(tmp_path):
    torch.set_num_threads(1)
    train.seed_everything(84, strict=True)
    root = tmp_path/'data'
    front = root/'raw/FRONT'
    front.mkdir(parents=True)
    y, x = np.mgrid[-70:71, -70:71]
    valid = x*x + y*y < 52**2
    for phase, jump in [('pre', 0.), ('post', .4)]:
        np.save(front/f'1_{phase}.npy', (44 + .01*x + .03*np.cos(y) + jump)*valid)
    values = [60., .7, 45., 530.]
    stats = dict(clinical=dict(mean=[50., 1., 44., 540.],std=[10., .4, 1., 25.]),
                 image=dict(minimum=40.,scale=10.,mean_change=np.full((128,128),.01).tolist()),
                 sia=dict(mean=[.2,.3],std=[.5,.6],polar_median_magnitude=.5,polar_initial_phase=.4))
    flags = ['--model','fm_sia','--data_root',str(root),'--excel_path',str(root/'book'),'--conditions',*CASE_FIELDS,
             '--sia_prediction','polar_direct','--image_backbone','power_change_fno','--mean_change_reference',
             '--image_loss_units','diopter','--fusion_method','film','--lambda_sia','1','--device','cpu',
             '--fno_modes','6','6','--fno_hidden_channels','8','--fno_layers','2','--strict_determinism','--invalid_zero']
    args = train.get_args(flags + ['--curvature_flow','local'])
    for mode in ('pooled', 'source'):
        assert train.get_args(flags + ['--curvature_flow',mode]).curvature_flow == mode
    with pytest.raises(ValueError, match='Power curvature'):
        train.get_args(flags + ['--curvature_flow','local','--tomography','full'])
    df = pd.DataFrame([dict(label_index=1, delta_front_X=.4, delta_front_Y=.2, **dict(zip(CASE_FIELDS,values)))])
    dataset = train.make_dataset(args,df,[1],stats,training=True)
    batch = torch.utils.data.default_collate([dataset[0]])
    model, cpu = train.build_model(args,stats), torch.device('cpu')
    optimizer = torch.optim.AdamW(model.parameters(),lr=args.lr)
    scores = train.train_one_epoch(model,[batch],optimizer,cpu,balancer=train.build_task_balancer(args,model,cpu))
    assert np.isfinite(scores['loss'])
    for part in (model.condition_encoder, model.unet.fno, model.sia_readout):
        assert any(optimizer.state[p].get('exp_avg',torch.zeros(1)).abs().sum() > 0 for p in part.parameters())
    model.eval()
    point = train.sample_batch(model,batch,args,cpu)
    alt = dict(batch, input=torch.where(batch['mask_pre'].bool(), batch['input'], torch.nan),
               target=torch.full_like(batch['target'],torch.nan), mask_post=torch.zeros_like(batch['mask_post']))
    again = train.sample_batch(model,alt,args,cpu)
    for key in ('pred','sia','sia_vector'):
        torch.testing.assert_close(point[key],again[key])
    torch.testing.assert_close(point['sia_vector'].norm(dim=-1), point['sia'])
    checkpoint = tmp_path/'selected.pth'
    try:
        torch.save(dict(pipeline_version=train.PIPELINE_VERSION,config=train.run_config(args),
                        model=model.state_dict(),stats=stats,ema=None),checkpoint)
        restored, config, saved, _ = load_checkpoint(checkpoint,'cpu',cpu_threads=1)
    finally:
        checkpoint.unlink(missing_ok=True)
    _, arrays = predict_case(restored, config, saved, cpu, front/'1_pre.npy',values)
    expected = np.where(batch['mask_pre'][0,0].numpy(), point['pred'][0,0].numpy()*10+40, np.nan)
    np.testing.assert_allclose(arrays['post_prediction_raw'],expected,atol=2e-5)
    np.testing.assert_allclose(arrays['sia_vector_samples'][0],point['sia_vector'][0].numpy(),atol=2e-5)
