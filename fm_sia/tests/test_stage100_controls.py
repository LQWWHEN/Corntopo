"""Check each new single-module path once, without optimization or patient inputs."""
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'cddpm'))
import train
from case_context import CASE_FIELDS
from model.module_controls import CONTROLS, aperture_active, feature_control
from model.split_kernel import PHASE_DIM, RADIUS_DIM, patient_references


def arguments(extra):
    return train.get_args(['--model', 'fm_sia', '--data_root', '.', '--excel_path', 'synthetic',
                           '--conditions', *CASE_FIELDS, '--sia_prediction', 'polar_direct',
                           '--image_backbone', 'power_change_fno', '--mean_change_reference',
                           '--image_loss_units', 'diopter', '--fusion_method', 'film',
                           '--device', 'cpu', '--fno_modes', '6', '6', '--fno_hidden_channels', '8',
                           '--fno_layers', '2', '--curvature_flow', 'source', '--split_kernel_readout', *extra])


def test_cli_and_bank():
    assert 'module_control' not in train.run_config(arguments([]))
    assert train.saved_config_value({}, 'module_control') == 'none'
    with pytest.raises(ValueError, match='meridian'):
        arguments(['--module_control', 'fixed_frame'])
    with pytest.raises(ValueError, match='aperture'):
        arguments(['--module_control', 'native_moments'])
    with pytest.raises(ValueError, match='meridian'):
        arguments(['--meridian_residual', '--module_control', 'without_power'])
    with pytest.raises(ValueError, match='meridian'):
        arguments(['--module_control', 'without_direct_power'])
    for name, a, b in [('without_clinical',0,4), ('without_coverage',4,19), ('without_power',19,34)]:
        bank = torch.arange(1.,1+7*34).reshape(7,34)
        changed = feature_control(bank, name)
        expected = bank.clone()
        expected[:, a:b] = 0.
        assert torch.equal(changed,expected) and (bank>0).all()
        assert torch.equal(changed[[2,6]],feature_control(bank[[2,6]],name))


@torch.no_grad()
def test_shared_power_removal():
    """Removing all power inputs eliminates the only difference between 090_1 and 098_1."""
    args = arguments(['--aperture_moments', '--module_control', 'without_power'])
    assert aperture_active(args)
    from model.split_kernel import ApertureMoments, moments, quadrature
    grid = quadrature()
    g = torch.Generator().manual_seed(225)
    pre = torch.randn(12, 1, 128, 128, generator=g)
    mask = torch.rand(pre.shape, generator=g) > .25
    clinical = torch.randn(12, 4, generator=g)
    rng = torch.get_rng_state()
    correction = ApertureMoments(grid)
    assert torch.equal(torch.get_rng_state(), rng) and not correction.state_dict()
    raw = [moments(pre, mask, clinical, grid, op) for op in (None, correction)]
    assert not torch.equal(raw[0][:, RADIUS_DIM:], raw[1][:, RADIUS_DIM:])
    def retained(z):
        mu = z[:-2].mean(0)
        sd = z[:-2].std(0, unbiased=False).clamp_min(1.e-8)
        return feature_control((z - mu) / sd, 'without_power')
    assert torch.equal(retained(raw[0]), retained(raw[1]))


@pytest.mark.parametrize('control', CONTROLS[1:])
@torch.no_grad()
def test_intervention(control):
    torch.set_num_threads(1)
    train.seed_everything(785, strict=True)
    extra = ['--meridian_residual'] if control in ('without_residual','fixed_frame','without_direct_power') else (
            ['--aperture_moments'] if control in ('native_moments','without_spectral') else [])
    args = arguments(['--module_control',control,*extra])
    assert train.run_config(args)['module_control']==control
    stats = dict(image=dict(scale=9., mean_change=torch.full((128,128),.02).tolist()),
                 sia=dict(mean=[0.,0.], std=[1.,1.], polar_median_magnitude=.35, polar_initial_phase=.2),
                 split_kernel=dict(center=[0.]*PHASE_DIM, scale=[1.]*PHASE_DIM))
    m = train.build_model(args,stats).eval()
    assert (m.aperture is not None)==aperture_active(args)==(control=='without_spectral')
    assert m.meridian_residual==(control in ('fixed_frame','without_direct_power'))
    m.radial_map[2].weight.normal_(0.,.05)
    m.phase_map[2].weight.normal_(0.,.05)
    x = feature_control(torch.randn(12,PHASE_DIM,dtype=torch.float64),control)
    q = torch.randn(12,2,dtype=torch.float64)
    m.training_support = x,q
    refs = torch.tensor(patient_references(list(range(12)),q)[0],dtype=torch.float64)[None]
    pre, clinical = torch.rand(1,1,128,128), torch.randn(1,4)
    mask = torch.ones_like(pre,dtype=torch.bool)
    mask[..., :15] = False
    pre = pre*mask
    now = m.inputs(pre,mask,clinical)
    assert torch.equal(feature_control(now, control),now)
    mapped, delta = m.transform(now)
    if control=='linear_readout':
        assert torch.equal(mapped[0], now[:,:RADIUS_DIM]) and torch.equal(mapped[1],now)
        assert delta.abs().sum()>0
    if control=='fixed_frame':
        assert (m.frame(x)[:,1]==0).all() and (m.frame(x)[:,0]>=0).all()
    if control=='without_direct_power':
        for z in (x, now):
            other=z.clone()
            other[:,RADIUS_DIM:]*=-1
            torch.testing.assert_close(m.transform(z),m.transform(other))
            torch.testing.assert_close(m.frame(z),-m.frame(other))
            assert m.frame(z).abs().sum()>0
    if control=='without_bridge':
        assert torch.equal(m.image_condition(pre,clinical,delta),m.image_condition(pre,clinical,delta+2))
    if control=='without_spatial':
        assert torch.equal(m.image_condition(pre,clinical,delta),m.image_condition(1-pre,clinical,delta))
    if control=='without_film':
        assert torch.equal(m.image_condition(pre,clinical,delta),m.image_condition(pre,3*clinical,delta))
    spectral=[]
    if control=='without_spectral':
        for layer in m.unet.fno.fno_blocks.convs:
            layer.register_forward_hook(lambda _,args,y: spectral.append(y.abs().max().item()))
    scores=m.train()(pre,pre+.03,sia_vector=q[:1].float(),clinical=clinical,pre_mask=mask,mask=mask,
                     training_reference=refs)
    assert torch.isfinite(scores['loss']) and scores['loss_power_detail']>0
    image=scores['loss_power_value']
    if control!='without_detail':
        image=image+scores['loss_power_detail']
    torch.testing.assert_close(scores['loss_image'],image)
    m.eval()
    m.compile_support()
    reference, velocity, _, _ = m.fields(pre,clinical,mask)
    if control=='without_mean':
        torch.testing.assert_close(reference,pre)
    if control=='without_smoothing':
        c=m.image_condition(pre,clinical,delta)
        direct=m.unet.velocity(torch.cat([reference,c],dim=1))[:,:1]
        torch.testing.assert_close(velocity,direct*mask)
    out=m.sample(pre,clinical,pre_mask=mask)
    assert torch.isfinite(out['pred']).all() and torch.isfinite(out['sia_vector']).all()
    if control in ('fixed_frame','linear_readout'):
        torch.testing.assert_close(out['sia_vector'],out['fixed_ridge_vector'])
    if control=='without_spectral':
        assert spectral and max(spectral)==0.
