"""Synthetic checks for the 071 center and residual transport on the native grid."""

from argparse import Namespace
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cddpm'))
from metrics import axis_details
from model.symmetric_residual_flow import DISTRIBUTION_STEPS, SymmetricResidualFlow


def fixture():
    torch.set_num_threads(1)
    torch.manual_seed(71)
    args = Namespace(image_size=128, sample_steps=100, ode_solver='euler', lambda_sia=1.,
                     conditions=list(range(4)), clinical_embed_dim=12, fno_modes=(4, 4),
                     fno_hidden_channels=8, fno_layers=1, fno_domain_padding=.05)
    # Deliberately unequal SIA scales catch accidental standardization of physical endpoints.
    stats = dict(image=dict(scale=4., mean_change=torch.full((128, 128), .125)),
                 sia=dict(mean=[0., -.375], std=[.75, 2.]))
    model = SymmetricResidualFlow(args, stats)
    pre = torch.rand(1, 1, 128, 128)
    known = torch.ones_like(pre, dtype=torch.bool)
    known[..., 0, :] = False
    common = known.clone()
    common[..., 1, :] = False
    clinical = torch.rand(1, 4)
    return model, pre, clinical, known, common


def has_finite_gradient(branch):
    grads = [parameter.grad for parameter in branch.parameters() if parameter.grad is not None]
    return bool(grads) and all(torch.isfinite(grad).all() for grad in grads) and any(
        torch.count_nonzero(grad) for grad in grads)


def test_roles_are_gradient_isolated_and_use_their_physical_losses():
    model, pre, clinical, known, common = fixture()
    post = (pre + .25).masked_fill(~common, float('nan'))
    truth = torch.tensor([[.1, -.25]])
    center = model.sample(pre, clinical=clinical, pre_mask=known)
    result = model(pre, post, truth, clinical, common, pre_mask=known, center_role=torch.tensor([True]))
    image_error_D = (center['pred'][common] - post[common]) * model.image_scale
    torch.testing.assert_close(result['loss_center_image'], image_error_D.square().mean())
    torch.testing.assert_close(result['loss_center_vector'], (center['sia_vector'] - truth).square().mean())
    result['loss'].backward()
    assert has_finite_gradient(model.center)
    assert all(parameter.grad is None for parameter in model.residual.parameters())

    model.zero_grad(set_to_none=True)
    noise = model.distribution_source([7], 2026, 1, pre)
    result = model(pre, post, truth, clinical, common, t=torch.tensor([.375]), noise=noise,
                   pre_mask=known, center_role=torch.tensor([False]))
    torch.testing.assert_close(result['loss'], result['loss_residual_image'] + result['loss_residual_vector'])
    result['loss'].backward()
    assert has_finite_gradient(model.residual)
    assert all(parameter.grad is None for parameter in model.center.parameters())

    source = torch.tensor([[[[2., -3.]]]])
    observed = torch.tensor([[[[True, False]]]])
    state, speed = model.training_path(torch.tensor([[[[6., float('nan')]]]]), source,
                                       torch.tensor([.25]), observed)
    torch.testing.assert_close(state, torch.tensor([[[[3., -3.]]]]))
    torch.testing.assert_close(speed, torch.tensor([[[[4., 0.]]]]))


@torch.no_grad()
def test_odd_velocity_and_fixed_euler_endpoints_keep_the_physical_center(monkeypatch):
    model, pre, clinical, known, _ = fixture()
    model.eval()
    monkeypatch.setattr(model.center.operator, 'velocity', lambda state: torch.zeros_like(pre))
    initial = model.sample(pre, clinical=clinical, pre_mask=known)
    torch.testing.assert_close(initial['sia_vector'], torch.zeros(1, 2), rtol=0., atol=0.)
    torch.testing.assert_close(initial['sia'], torch.zeros(1), rtol=0., atol=0.)
    assert model.sia_mean[1] != 0

    model.center.sia[-1].bias.copy_(torch.tensor([0., -.375]))
    points = model.sample(pre, clinical=clinical, noise=torch.ones(1, 2), pre_mask=known)
    torch.testing.assert_close(points['pred'], torch.where(known, pre + .125, 0.))
    torch.testing.assert_close(points['sia_vector'], torch.tensor([[0., -.375]]))
    torch.testing.assert_close(points['sia'], torch.tensor([.375]))
    q = points['sia_vector'].numpy()
    assert axis_details(q, q)['pred'][0] == 135.

    condition = model.prepare_residual_condition(pre, clinical, known)
    noise_image, noise_q = model.distribution_source([9], 2026, 1, pre)
    repeated = model.distribution_source([4, 9], 2026, 1, pre.expand(2, -1, -1, -1))
    torch.testing.assert_close(noise_image, repeated[0][1:], rtol=0., atol=0.)
    torch.testing.assert_close(noise_q, repeated[1][1:], rtol=0., atol=0.)
    time = torch.tensor([.5])
    image = torch.where(known, noise_image, 0.)
    v = model.residual(image, noise_q, time, condition)
    neg_v = model.residual(-image, -noise_q, time, condition)
    assert torch.count_nonzero(v[0]) and torch.count_nonzero(v[1])
    for a, b in zip(v, neg_v, strict=True):
        torch.testing.assert_close(a, -b, rtol=0., atol=0.)

    monkeypatch.setattr(model.residual, 'forward', lambda image, q, time, condition: (image * .25, q * -.5))
    image_delta, q_delta = model.sample_residual_from_condition(condition, noise_image, noise_q)
    other_image, other_q = model.sample_residual_from_condition(condition, -noise_image, -noise_q)
    torch.testing.assert_close(image_delta, image * (1 + .25 / DISTRIBUTION_STEPS)**DISTRIBUTION_STEPS)
    torch.testing.assert_close(q_delta, noise_q * (1 - .5 / DISTRIBUTION_STEPS)**DISTRIBUTION_STEPS)
    torch.testing.assert_close(other_image, -image_delta, rtol=0., atol=0.)
    torch.testing.assert_close(other_q, -q_delta, rtol=0., atol=0.)
    torch.testing.assert_close(
        (condition.center_image + image_delta / model.image_scale
         + condition.center_image + other_image / model.image_scale) / 2, points['pred'])
    torch.testing.assert_close((condition.center_q + q_delta + condition.center_q + other_q) / 2,
                               points['sia_vector'])
    assert '_metadata' not in model.state_dict()
