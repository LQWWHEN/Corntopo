"""Independent screened solve, meridian convention, control scoring and remote training step."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cddpm'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'research/detail_metrics'))
import train
from case_context import CASE_FIELDS
from model.screened_power import ScreenedGradient
from predict import load_checkpoint, predict_case
from score_saved_validation import score_image_control


def test_masked_solution_and_adjoint_on_disconnected_cells():
    torch.set_num_threads(1)
    torch.manual_seed(95)
    screen = ScreenedGradient().double()
    h,w = 7,9
    known = torch.ones(1,1,h,w,dtype=torch.float64)
    known[:, :, :, 4] = 0
    known[:, :, 2, 1] = 0
    cells = (torch.nn.functional.avg_pool2d(known, 2, 1)==1).double()
    d = []
    for i in range(h-1):
        for j in range(w-1):
            if torch.all(known[0,0,i:i+2,j:j+2]):
                for mode in (np.array([[-1.,1.],[-1.,1.]]),np.array([[1.,1.],[-1.,-1.]])):
                    row = np.zeros((h,w))
                    row[i:i+2,j:j+2] = mode/2
                    d.append(row.ravel())
    d = np.array(d)
    a = np.eye(h*w)+d.T@d
    b = torch.randn_like(known, requires_grad=True)
    expected = np.linalg.solve(a,b.detach().numpy().ravel())
    got = screen.solve(b,cells)
    assert np.linalg.norm(got.detach().numpy().ravel()-expected) < 8e-7 * b.norm().item()
    probe = torch.randn_like(known)
    grad = torch.autograd.grad((got*probe).sum(),b)[0]
    np.testing.assert_allclose(grad,screen.solve(probe,cells),atol=2e-12)
    field = torch.randn(1,2,h-1,w-1,dtype=known.dtype)
    torch.testing.assert_close((screen.gradient(b,cells)*field).sum(), (b*screen.adjoint(field,cells)).sum())
    q = torch.tensor([[.3,-.4]],dtype=b.dtype)
    logits = torch.randn(1,2,h,w,dtype=b.dtype,requires_grad=True)
    dx = screen(torch.where(known.bool(),b,torch.nan), known, logits, q, q.norm(dim=1))
    assert dx[known==0].count_nonzero()==0
    for half in (dx[..., :4], dx[..., 5:]):
        assert abs(half.sum().item()) < 1e-10
    assert torch.autograd.grad(dx.square().sum(),logits)[0].abs().sum() > 0


def test_meridional_guidance_rotation_reflection_and_zero():
    screen = ScreenedGradient().double()
    y,x = torch.meshgrid(torch.arange(6), torch.arange(7), indexing='ij')
    ramp = (4*x-3*y).double()[None,None]
    grad = screen.gradient(ramp,torch.ones_like(ramp[...,:-1,:-1]))
    np.testing.assert_allclose(grad[0,:,0,0],[4.,3.])
    rates = torch.tensor([.75,.25],dtype=grad.dtype)[None,:,None,None]
    theta = .43
    rot = lambda t: torch.tensor([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]],dtype=grad.dtype)
    q = torch.tensor([[.8,0.]],dtype=grad.dtype,requires_grad=True)
    mag = q.norm(dim=1)
    def apply(dx,v):
        return sum(screen.guidance(dx,rates,v,v.norm(dim=1)))
    full = apply(grad,q)
    np.testing.assert_allclose(full[0,:,0,0].detach(), [-4*(.5+.25*.8/1.8), -3*(.5-.25*.8/1.8)])
    transform = lambda r,g: torch.einsum('ij,bjhw->bihw',r,g)
    torch.testing.assert_close(apply(transform(rot(theta),grad),q@rot(2*theta).T),transform(rot(theta),full))
    flip = torch.diag(grad.new_tensor([1.,-1.]))
    qr = q@rot(2*theta).T
    torch.testing.assert_close(apply(transform(flip,grad), qr@flip),transform(flip,apply(grad,qr)))
    torch.testing.assert_close(apply(grad, q*0), -.5*grad)
    assert torch.autograd.grad(full.square().sum(),q)[0].abs().sum()>0
    known = torch.ones_like(ramp)
    logits = torch.randn(1,2,6,7,dtype=grad.dtype)
    delta,iso = screen(torch.ones_like(ramp)*4,known,logits,q,mag,True)
    assert delta.count_nonzero()==iso.count_nonzero()==0
    delta,iso = screen(ramp,known,logits,q,mag,True)
    assert (delta-iso).abs().max()>1e-5
    torch.testing.assert_close(iso,screen(ramp,known,logits,q*0,mag*0))


def test_screened_controls_update_and_reload(tmp_path):
    torch.set_num_threads(1)
    train.seed_everything(95, strict=True)
    root = tmp_path/'data'
    front = root/'raw/FRONT'
    front.mkdir(parents=True)
    y, x = np.mgrid[-70:71, -70:71]
    valid = (x*x + y*y < 52**2) & ((x != 8) | (y > 23))
    pre = 44 + .01*x + .03*np.cos(y) + .1 * np.sin(.5 * x) * np.cos(.1 * y)
    for name, jump in [('pre', 0.), ('post', .4)]:
        np.save(front/f'1_{name}.npy', (pre + jump)*valid)
    values = [60., .7, 45., 530.]
    stats = dict(clinical=dict(mean=[50., 1., 44., 540.],std=[10., .4, 1., 25.]),
                 image=dict(minimum=40.,maximum=50.,scale=10.,mean_change=np.full((128,128),.01).tolist()),
                 sia=dict(mean=[.2,.3],std=[.5,.6],polar_median_magnitude=.5,polar_initial_phase=.4))
    flags = ['--model','fm_sia','--data_root',str(root),'--excel_path',str(root/'book'),'--conditions',*CASE_FIELDS,
             '--sia_prediction','polar_direct','--image_backbone','power_change_fno','--mean_change_reference',
             '--image_loss_units','diopter','--fusion_method','film','--lambda_sia','1','--device','cpu',
             '--fno_modes','6','6','--fno_hidden_channels','8','--fno_layers','2','--strict_determinism',
             '--invalid_zero','--save_predictions','--curvature_flow']
    args = train.get_args(flags + ['screened'])
    df = pd.DataFrame([dict(label_index=1, delta_front_X=.4, delta_front_Y=.2, **dict(zip(CASE_FIELDS,values)))])
    sample = train.make_dataset(args, df, [1], stats, training=True)[0]
    batch = torch.utils.data.default_collate([sample])
    parent_args = train.get_args(flags + ['source'])
    train.seed_everything(95, strict=True)
    parent = train.build_model(parent_args, stats)
    train.seed_everything(95, strict=True)
    model, cpu = train.build_model(args, stats), torch.device('cpu')
    image = train.sample_batch(parent.eval(), batch, parent_args, cpu)['pred']
    start = train.sample_batch(model.eval(), batch, args, cpu)
    torch.testing.assert_close(start['pred_no_screen'], image, rtol=0., atol=0.)
    out = train.forward_batch(model.train(), batch, cpu)
    joint = torch.autograd.grad(out['loss_image'],out['q_clean'])[0]
    assert torch.isfinite(joint).all() and joint.abs().sum()>0
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scores = train.train_one_epoch(model, [batch], optimizer, cpu, balancer=train.build_task_balancer(args,model,cpu))
    assert np.isfinite(scores['loss'])
    for part in (model.condition_encoder, model.unet.fno, model.sia_readout):
        assert any(optimizer.state[p].get('exp_avg', torch.zeros(1)).abs().sum() > 0 for p in part.parameters())
    model.eval()
    point = train.sample_batch(model, batch, args, cpu)
    perturbed = dict(batch, input=torch.where(batch['mask_pre'].bool(), batch['input'], torch.nan),
                     target=torch.full_like(batch['target'], torch.nan), mask_post=torch.zeros_like(batch['mask_post']))
    again = train.sample_batch(model, perturbed, args, cpu)
    for key in ('pred','sia_vector','sia','pred_no_screen','pred_isotropic'):
        torch.testing.assert_close(point[key], again[key])
    destination = tmp_path/'val'
    train.evaluate(model, [batch], cpu, args, stats, destination, partition='val')
    pixels = int((batch['mask_pre']*batch['mask_post']).sum())
    params = (destination, dict(val=[1]), args, 'validation',
              np.array(stats['image']['mean_change'])*10., stats['image'], pixels)
    for name in ('isotropic','no_screen'):
        result = score_image_control(*params, name)
        assert result['images']==1 and result['valid_pixels']==pixels
        path = destination / f'000000_{name}_raw.npy'
        image = np.load(path)
        expected = point['pred_'+name][0,0].numpy()*10. + 40.
        np.testing.assert_allclose(image[np.isfinite(image)],expected[np.isfinite(image)],atol=1e-6)
    np.save(path, image + .2)
    with pytest.raises(ValueError, match='digest'):
        score_image_control(*params, name)
    checkpoint = tmp_path/'selected.pth'
    try:
        torch.save(dict(pipeline_version=train.PIPELINE_VERSION,config=train.run_config(args),
                        model=model.state_dict(),stats=stats,ema=None),checkpoint)
        restored, config, saved, _ = load_checkpoint(checkpoint, 'cpu', cpu_threads=1)
    finally:
        checkpoint.unlink(missing_ok=True)
    _, arrays = predict_case(restored, config, saved, cpu, front/'1_pre.npy', values)
    np.testing.assert_allclose(arrays['post_prediction_raw'], np.load(destination/'000000_pred_raw.npy'), atol=2e-5)
    np.testing.assert_allclose(arrays['sia_vector_samples'][0], point['sia_vector'][0].numpy(), atol=2e-5)
