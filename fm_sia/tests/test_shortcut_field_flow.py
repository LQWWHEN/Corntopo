"""Synthetic boundary, bootstrap, masking and checkpoint checks for 072."""

from argparse import Namespace
from io import BytesIO
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cddpm'))
from model.shortcut_field_flow import BASE_STEP, ENDPOINT_STEPS, ShortcutCondition, ShortcutFieldFlow


def synthetic_inputs(batch=1, lambda_sia=1.):
    torch.set_num_threads(1)
    torch.manual_seed(72)
    args = Namespace(image_size=128, sample_steps=100, ode_solver='euler', lambda_sia=lambda_sia,
                     conditions=list(range(4)), clinical_embed_dim=12, fno_modes=(4, 4),
                     fno_hidden_channels=8, fno_layers=1, fno_domain_padding=.05)
    stats = dict(image=dict(scale=4., mean_change=torch.full((128, 128), .125)),
                 sia=dict(mean=[.25, -.5], std=[.75, 2.]))
    pre = torch.rand(batch, 1, 128, 128)
    known = torch.ones_like(pre, dtype=torch.bool)
    known[..., 0, :] = False
    common = known.clone()
    common[..., 1, :] = False
    return args, stats, pre, torch.rand(batch, 4), known, common


def test_physical_boundary_and_missing_pixel_bridge(monkeypatch):
    args, stats, pre, clinical, known, _ = synthetic_inputs()
    model = ShortcutFieldFlow(args, stats).eval()
    with torch.no_grad():
        zero = model.sample(pre, clinical=clinical, pre_mask=known)
        torch.testing.assert_close(zero['sia_vector'], torch.zeros(1, 2), rtol=0., atol=0.)
        model.center.sia[-1].bias.copy_(torch.tensor([0., -.375]))
    point = model.sample(pre, clinical=clinical, noise=torch.ones(1, 2), pre_mask=known)
    condition = model.prepare_flow_condition(pre, clinical, known)
    image, q = model.distribution_source([9], 2026, index=1, pre=pre)
    repeated = model.distribution_source([4, 9], 2026, 1, pre.expand(2, -1, -1, -1))
    torch.testing.assert_close(image, repeated[0][1:], rtol=0., atol=0.)
    torch.testing.assert_close(q, repeated[1][1:], rtol=0., atol=0.)

    monkeypatch.setattr(model.correction, 'forward',
                        lambda image, q, time, span, condition: (torch.full_like(image, 7.), torch.full_like(q, -4.)))
    t = torch.zeros(1)
    image_velocity, q_velocity = model.velocity(image, q, t, t, condition)
    expected = torch.where(known, (point['pred'] - condition.reference) * model.image_scale - image, 0.)
    torch.testing.assert_close(image_velocity, expected, rtol=0., atol=0.)
    torch.testing.assert_close(q_velocity, point['sia_vector'] - q, rtol=0., atol=0.)
    torch.testing.assert_close(point['sia'], torch.tensor([.375]))

    def grid(values):
        return torch.tensor([[[values]]])

    states, _, speeds, _ = model._bridge(grid([True, True, False]), grid([True, False, False]),
                                         grid([6., float('nan'), float('nan')]), q, grid([2., -3., 14.]), q, torch.tensor([.25]))
    torch.testing.assert_close(states, grid([3., -3., 0.]))
    torch.testing.assert_close(speeds, grid([4., 0., 0.]))


def test_teacher_advances_before_second_evaluation_and_detaches(monkeypatch):
    args, stats, *_ = synthetic_inputs()
    model = ShortcutFieldFlow(args, stats)
    image = torch.tensor([[[[2., 0.]]], [[[4., 0.]]]], requires_grad=True)
    q = torch.tensor([[2., 3.], [4., 5.]], requires_grad=True)
    mask = torch.tensor([[[[True, False]]], [[[True, False]]]])
    condition = ShortcutCondition(image, image, image, q, mask, image, q)
    time = torch.tensor([.25, .5])
    widths = torch.tensor([.125, .5])
    teacher = torch.tensor(2., requires_grad=True)
    calls = []

    def velocity(image, q, time, span, state):
        calls.append((image.clone(), q.clone(), time.clone(), span.clone(), state, torch.is_grad_enabled()))
        return torch.where(mask, image + time[:, None, None, None] * teacher, 0.), q * teacher

    monkeypatch.setattr(model, 'velocity', velocity)
    result = model.shortcut_target(image, q, time, widths, condition)
    assert len(calls) == 2 and all(call[4] is condition and not call[5] for call in calls)
    assert all(not item.requires_grad for item in result)
    half = widths / 2
    teacher_spans = torch.tensor([0., .25])
    for call in calls:
        torch.testing.assert_close(call[3], teacher_spans)
    first_image = torch.where(mask, image + time[:, None, None, None] * teacher, 0.)
    first_q = q * teacher
    mid_image = image + half[:, None, None, None] * first_image
    mid_q = q + half[:, None] * first_q
    torch.testing.assert_close(calls[1][0], mid_image)
    torch.testing.assert_close(calls[1][1], mid_q)
    torch.testing.assert_close(calls[1][2], time + half)
    second_image = torch.where(mask, mid_image + (time + half)[:, None, None, None] * teacher, 0.)
    torch.testing.assert_close(result[0], (first_image + second_image) / 2)
    torch.testing.assert_close(result[1], (first_q + mid_q * teacher) / 2)


def test_mixed_batch_losses_and_endpoint_checkpoint(monkeypatch):
    args, stats, pre, clinical, known, common = synthetic_inputs(batch=2, lambda_sia=1.5)
    model = ShortcutFieldFlow(args, stats)
    noise = model.distribution_source([3, 11], 2026, 7, pre)
    time, span = torch.tensor([.25, .75]), torch.tensor([0., .25])
    monkeypatch.setattr(model, '_training_schedule', lambda pre, time_arg: (time, span))
    post = (pre + .2).masked_fill(~common, float('nan'))
    q = torch.tensor([[.1, -.25], [-.5, .75]])
    official = model.sample(pre, clinical=clinical, pre_mask=known)
    condition = model.prepare_flow_condition(pre, clinical, known)
    with torch.no_grad():
        image, q_state, image_velocity, q_velocity = model._bridge(
            known, common, (post - condition.reference) * model.image_scale, q, *noise, time)
        expected_image, expected_q = model.velocity(image, q_state, time, span, condition)
        teacher_image, teacher_q = model.shortcut_target(image[1:], q_state[1:], time[1:], span[1:], condition.select(slice(1, None)))
        expected_image_target = torch.cat((image_velocity[:1], teacher_image))
        expected_q_target = torch.cat((q_velocity[:1], teacher_q))
    result = model(pre, post, q, clinical, common, noise=noise, pre_mask=known)
    image_flow = (expected_image[common] - expected_image_target[common]).square().mean()
    center_image = ((official['pred'][common] - post[common]) * model.image_scale).square().mean()
    torch.testing.assert_close(result['loss_flow_image'], image_flow)
    torch.testing.assert_close(result['loss_center_image'], center_image)
    torch.testing.assert_close(result['loss_flow_vector'], (expected_q - expected_q_target).square().mean())
    torch.testing.assert_close(result['loss_center_vector'], (official['sia_vector'] - q).square().mean())
    torch.testing.assert_close(result['loss'], result['loss_image'] + args.lambda_sia * result['loss_sia'])
    result['loss'].backward()
    for branch in (model.center, model.correction):
        gradients = [param.grad for param in branch.parameters() if param.grad is not None]
        assert gradients and all(torch.isfinite(grad).all() for grad in gradients)
        assert any(torch.count_nonzero(grad) for grad in gradients)

    checkpoint = BytesIO()
    state = model.state_dict()
    assert '_metadata' not in state
    torch.save(state, checkpoint)
    checkpoint.seek(0)
    restored = ShortcutFieldFlow(args, stats).eval()
    restored.load_state_dict(torch.load(checkpoint, weights_only=True), strict=True)
    model.eval()
    condition = model.prepare_flow_condition(pre, clinical, known)
    endpoints = model.sample_endpoint_from_condition(condition, *noise, steps=1)
    actual = restored.sample_endpoint_from_condition(restored.prepare_flow_condition(pre, clinical, known), *noise)
    for name in ('pred', 'sia_vector', 'sia'):
        torch.testing.assert_close(actual[name], endpoints[name], rtol=0., atol=0.)
        assert torch.isfinite(actual[name]).all()

    calls = []

    def fixed_velocity(image, q, time, span, state):
        calls.append((time.item(), span.item()))
        return state.pre_mask.to(image) * .25, torch.full_like(q, -.5)

    monkeypatch.setattr(restored, 'velocity', fixed_velocity)
    for steps in ENDPOINT_STEPS:
        calls.clear()
        one_eye = condition.select(slice(1))
        output = restored.sample_endpoint_from_condition(one_eye, noise[0][:1], noise[1][:1], steps=steps)
        width = 1 / steps
        assert calls == [(i * width, 0. if width == BASE_STEP else width) for i in range(steps)]
        expected = torch.where(one_eye.pre_mask, one_eye.reference + (noise[0][:1] + .25) / model.image_scale, 0.)
        torch.testing.assert_close(output['pred'], expected)
        torch.testing.assert_close(output['sia_vector'], noise[1][:1] - .5)
