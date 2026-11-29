import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cddpm'))
from model.polar_sia import decode_polar,periodic_axis_loss
from train import get_args,fit_sia_stats,build_model,PIPELINE_VERSION
from task_balancing import build_task_balancer
from predict import load_checkpoint

torch.set_num_threads(1)


def arguments(extra=()):
    return get_args(['--excel_path','unused','--data_root','unused','--sia_prediction','polar_direct',
        '--lambda_sia','1','--conditions','pre_age_years','--fusion_method','film','--sample_steps','2',*extra])


def statistics(args):
    df=pd.DataFrame(dict(label_index=[1,2,3],delta_front_X=[1.,0.,999.],delta_front_Y=[0.,1.,-999.]))
    return df,{'sia':fit_sia_stats(args,df,[1,2])}


def test_clinical_field_combinations_preserve_parent_and_mask_both_branches():
    import itertools
    fields=['age','cylinder','Kmax','thickness']
    flags=['--image_backbone','fno','--fno_modes','4','4','--fno_hidden_channels','8',
           '--fno_layers','1','--conditions',*fields]
    args=arguments(flags)
    _,stats=statistics(args)
    torch.manual_seed(125)
    parent=build_model(args,stats).eval()
    image=torch.rand(2,1,32,32)
    x=torch.randn(2,4)
    with torch.no_grad():
        parent.sia_readout[-1].weight.normal_()
        for size in (1,2,3):
            for kept in itertools.combinations(fields,size):
                model=build_model(arguments([*flags,'--clinical_keep_fields',*kept]),stats).eval()
                model.load_state_dict(parent.state_dict(),strict=True)
                mask=torch.tensor([f in kept for f in fields])
                features=parent.condition_encoder(image)
                reference=x.masked_fill(~mask,0.)
                torch.testing.assert_close(model.sia_features(features,x),parent.sia_features(features,reference))
                torch.testing.assert_close(model.prepare_image_condition(features,x,None),
                                           parent.prepare_image_condition(features,reference,None))
                expected=parent.sample(image,clinical=reference,steps=1)
                actual=model.sample(image,clinical=x,steps=1)
                for key in ('pred','sia_vector'):
                    torch.testing.assert_close(actual[key],expected[key],rtol=0,atol=0)


def test_polar_periodicity_consistency_and_separate_output_gradients():
    raw=torch.tensor([[.3,math.radians(2)],[.3,math.radians(362)],[-20.,0.]],dtype=torch.float64,requires_grad=True)
    q,magnitude,phase=decode_polar(raw)
    torch.testing.assert_close(q.norm(dim=-1),magnitude)
    torch.testing.assert_close(q[0],q[1])
    target=torch.tensor([[math.cos(math.radians(358)),math.sin(math.radians(358))],
                         [0.,0.],[.05,0.]],dtype=torch.float64)
    axis=periodic_axis_loss(phase,target,.1)
    assert axis.item()==pytest.approx(1-math.cos(math.radians(4)))
    grad,=torch.autograd.grad(axis,raw,retain_graph=True)
    assert torch.count_nonzero(grad[:,0])==0 and torch.count_nonzero(grad[1:])==0
    radial=F.l1_loss(magnitude,torch.tensor([2.,2.,2.],dtype=torch.float64))
    grad,=torch.autograd.grad(radial,raw)
    assert torch.count_nonzero(grad[:,1])==0 and torch.isfinite(grad).all()


def test_undefined_and_near_zero_axes_have_finite_zero_loss():
    phase=torch.tensor([0.,100.],requires_grad=True)
    loss=periodic_axis_loss(phase,torch.tensor([[0.,0.],[.05,0.]]),.1)
    assert loss.item()==0
    loss.backward();torch.testing.assert_close(phase.grad,torch.zeros_like(phase))
    assert periodic_axis_loss(phase,torch.zeros(2,2),0).item()==0


def test_fitted_and_zero_bias_models_differ_only_in_the_initial_output_bias():
    flags = ['--image_backbone', 'fno', '--fno_modes', '4', '4',
             '--fno_hidden_channels', '8', '--fno_layers', '1']
    args = arguments(flags)
    _, stats = statistics(args)
    torch.manual_seed(123)
    parent = build_model(args, stats)
    torch.manual_seed(123)
    ablated = build_model(arguments([*flags, '--zero_polar_bias']), stats)
    different = [k for k,v in parent.state_dict().items() if not torch.equal(v, ablated.state_dict()[k])]
    assert different == [f'sia_readout.{len(parent.sia_readout)-1}.bias']
    raw = ablated.sia_readout[-1](torch.ones(1, ablated.sia_readout[-1].in_features))
    vector, magnitude, phase = decode_polar(raw)
    torch.testing.assert_close(magnitude, torch.tensor([math.log(2)]))
    torch.testing.assert_close(phase, torch.zeros(1))
    torch.testing.assert_close(vector, torch.tensor([[math.log(2), 0.]]))


def test_component_supervision_matches_cartesian_objective_with_identical_initial_polar_predictions():
    flags = ['--image_backbone', 'fno', '--fno_modes', '4', '4',
             '--fno_hidden_channels', '8', '--fno_layers', '1']
    args = arguments(flags)
    _, stats = statistics(args)
    torch.manual_seed(12)
    parent = build_model(args, stats)
    torch.manual_seed(12)
    ablated = build_model(arguments([*flags, '--polar_component_objective']), stats)
    pre = torch.rand(2, 1, 32, 32)
    clinical = torch.rand(2, 1)
    target = torch.tensor([[.02, -.04], [.7, -.6]])
    time = torch.tensor([.25, .75])
    actual = ablated(pre, pre+.25, target, clinical=clinical, t=time)
    original = parent(pre, pre+.25, target, clinical=clinical, t=time)
    for key in ('q_clean','velocity_pred','loss_sia','loss_image'):
        torch.testing.assert_close(actual[key], original[key], rtol=0, atol=0)
    expected = F.huber_loss(actual['q_clean'], target)
    torch.testing.assert_close(actual['loss_vector'], expected)
    torch.testing.assert_close(actual['loss'], actual['loss_image']+actual['loss_sia']+expected)
    actual['loss'].backward()
    assert torch.all(ablated.sia_readout[-1].bias.grad.abs()>0)


@pytest.mark.parametrize('arm', ['mean_only','head_only','constant_clinical','neutral_radius','neutral_phase',
                                 'stable_components','all_directions','affine_periodic'])
def test_paper_ablation(arm):
    flags = ['--image_backbone','fno','--fno_modes','4','4','--fno_hidden_channels','8','--fno_layers','1']
    args = arguments(flags)
    _, stats = statistics(args)
    if arm == 'stable_components':
        flags.append('--polar_component_objective')
    model = build_model(arguments(flags+['--polar_ablation',arm]), stats)
    pre = torch.rand(2,1,32,32)
    clinical = torch.tensor([[1.],[-2.]])
    features = model.condition_encoder(pre)
    joined = model.sia_features(features, clinical)
    target = torch.tensor([[.02,.01],[.6,-.5]])
    actual = model(pre, pre+.2, target, clinical=clinical, t=torch.tensor([.2,.5]))
    if arm == 'mean_only':
        channels = features[-1].shape[1]
        assert joined[:,:channels].abs().sum()>0 and joined[:,channels:3*channels].count_nonzero()==0
    elif arm == 'head_only':
        assert not joined.requires_grad and actual['q_clean'].requires_grad and actual['loss_image'].requires_grad
    elif arm == 'constant_clinical':
        torch.testing.assert_close(joined,model.sia_features(features,-clinical))
        torch.testing.assert_close(model.prepare_image_condition(features,clinical,None),
                                   model.prepare_image_condition(features,-clinical,None))
    elif arm.startswith('neutral_'):
        bias=model.sia_readout[-1].bias
        index=0 if arm=='neutral_radius' else 1
        assert bias[index]==0 and bias[1-index]!=0
    elif arm == 'stable_components':
        torch.testing.assert_close(actual['loss_vector'],F.huber_loss(actual['q_clean'][1:],target[1:]))
        empty=model(pre,pre+.2,target*.01,clinical=clinical)
        assert empty['loss_vector'].item()==0
    else:
        q=actual['q_clean']
        angle=torch.atan2(q[:,1],q[:,0])
        valid=0. if arm=='all_directions' else .1
        torch.testing.assert_close(actual['loss_axis'],periodic_axis_loss(angle,target,valid))
        if arm=='affine_periodic':
            assert hasattr(model,'decoder_origin')
    assert torch.isfinite(actual['loss'])


def test_linearized_decoder_matches_parent_value_jacobian_and_initial_loss_gradients():
    flags = ['--polar_component_objective', '--image_backbone','fno','--fno_modes','4','4',
             '--fno_hidden_channels','8','--fno_layers','1']
    args = arguments(flags)
    _, stats = statistics(args)
    torch.manual_seed(17)
    parent = build_model(args, stats)
    torch.manual_seed(17)
    model = build_model(arguments([*flags,'--linearized_polar_decoder']), stats)
    assert dict(model.named_parameters()).keys() == dict(parent.named_parameters()).keys()
    for name,value in parent.named_parameters():
        torch.testing.assert_close(model.get_parameter(name), value, atol=0, rtol=0)
    origin = model.decoder_origin.clone()
    reference = lambda x: decode_polar(x[None])[0][0]
    linear = lambda x: model.decode_output(x[None])[0][0]
    jacobian = torch.autograd.functional.jacobian(reference, origin)
    torch.testing.assert_close(torch.autograd.functional.jacobian(linear, origin), jacobian)
    torch.testing.assert_close(linear(origin), reference(origin))
    image = torch.rand(2,1,32,32)
    inputs = dict(clinical=torch.rand(2,1),t=torch.tensor([.2,.8]))
    target = torch.tensor([[.7,-.2],[-.3,.9]])
    for instance in (model,parent):
        output = instance(image, image+.2, target, **inputs)
        output['loss'].backward()
    for first,second in zip(model.sia_readout[-1].parameters(), parent.sia_readout[-1].parameters()):
        torch.testing.assert_close(first.grad, second.grad)
    shift = torch.tensor([.8,1.1])
    with torch.no_grad():
        model.sia_readout[-1].bias.add_(shift)
    torch.testing.assert_close(model.decoder_origin, origin, atol=0, rtol=0)
    expected = reference(origin) + jacobian @ shift
    assert not torch.allclose(expected, reference(origin+shift))
    torch.testing.assert_close(torch.autograd.functional.jacobian(linear, origin+shift), jacobian)
    trained = model(image, image+.2, target, **inputs)
    sampled = model.sample(image, clinical=inputs['clinical'])
    torch.testing.assert_close(trained['q_clean'], expected.expand_as(target))
    torch.testing.assert_close(sampled['sia_vector'], trained['q_clean'])
    torch.testing.assert_close(sampled['sia'], trained['q_clean'].norm(dim=-1))
    assert 'decoder_origin' in model.state_dict()


def test_polar_statistics_are_training_only_and_handle_zero_targets():
    args=arguments();df,stats=statistics(args)
    assert stats['sia']['polar_median_magnitude']==1
    assert stats['sia']['polar_initial_phase']==pytest.approx(math.pi/4)
    assert stats['sia']['polar_axis_training_count']==2
    df.loc[2,['delta_front_X','delta_front_Y']]=[-99999,99999]
    assert fit_sia_stats(args,df,[1,2])==stats['sia']
    df.loc[:1,['delta_front_X','delta_front_Y']]=0
    empty=fit_sia_stats(args,df,[1,2])
    assert empty['polar_axis_training_count']==0 and empty['polar_initial_phase']==0
    assert empty['polar_median_magnitude']==0


def test_parent_capacity_image_initialization_and_full_task_gradient_contract():
    args=arguments();_,stats=statistics(args)
    torch.manual_seed(12);model=build_model(args,stats)
    parent_args=arguments(['--sia_prediction','axial_direct'])
    torch.manual_seed(12);parent=build_model(parent_args,stats)
    assert sum(p.numel() for p in model.parameters())==sum(p.numel() for p in parent.parameters())
    for key,value in model.state_dict().items():
        if key!='sia_readout.2.bias':torch.testing.assert_close(value,parent.state_dict()[key])
    pre=torch.rand(1,1,32,32,requires_grad=True);post=torch.rand_like(pre,requires_grad=True)
    clinical=torch.tensor([[.2]],requires_grad=True);gt=torch.tensor([[.6,-.3]])
    initial=model(pre,post,gt,clinical=clinical)
    torch.testing.assert_close(initial['sia_clean'],torch.ones(1))
    assert build_task_balancer(args,model,'cpu') is None
    with torch.no_grad():model.sia_readout[-1].weight.normal_(0,.01)
    a=model(pre,post,gt,clinical=clinical,t=torch.tensor([.1]))
    b=model(pre,post+10,gt,clinical=clinical,t=torch.tensor([.9]),noise=torch.ones(1,2)*100)
    torch.testing.assert_close(a['q_clean'],b['q_clean'])
    torch.testing.assert_close(a['q_clean'].norm(dim=-1),a['sia_clean'])
    torch.testing.assert_close(a['loss'],a['loss_image']+a['loss_sia']+a['loss_axis'])
    gradients=torch.autograd.grad(a['q_clean'].sum(),(pre,clinical,post),retain_graph=True,allow_unused=True)
    assert gradients[2] is None
    assert all(g is not None and torch.isfinite(g).all() and g.abs().sum()>0 for g in gradients[:2])
    a['loss'].backward()
    for parameter in (model.condition_encoder.in_conv.weight,model.sia_readout[-1].weight,model.unet.out.weight):
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum()>0
    model.eval()
    output=model.sample(pre.detach(),clinical=clinical.detach())
    torch.testing.assert_close(output['sia_vector'].norm(dim=-1),output['sia'])


def test_polar_fno_checkpoint_roundtrip(tmp_path):
    pytest.importorskip('neuralop')
    args=arguments(['--image_backbone','fno','--fno_modes','4','4','--fno_hidden_channels','8','--fno_layers','1'])
    _,stats=statistics(args);model=build_model(args,stats).eval()
    pre=torch.rand(1,1,32,32);clinical=torch.zeros(1,1)
    before=model.sample(pre,clinical=clinical)
    path=tmp_path/'temporary.pth'
    torch.save(dict(pipeline_version=PIPELINE_VERSION,config=vars(args),stats=stats,
                    model=model.state_dict(),ema=None),path)
    restored,_,_,_=load_checkpoint(path,'cpu')
    after=restored.sample(pre,clinical=clinical)
    for key in ('pred','sia','sia_vector'):torch.testing.assert_close(before[key],after[key])
    path.unlink()


@pytest.mark.parametrize('extra',[
    ['--sia_mode','scalar'],['--loss_balance','gradnorm'],['--lambda_sia','0'],
    ['--eye_frame','right'],['--lambda_axis','0'],['--axis_loss_min_magnitude','-1'],
])
def test_polar_cli_rejects_incompatible_objectives(extra):
    with pytest.raises(ValueError):arguments(extra)
