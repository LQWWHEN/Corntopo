"""One synthetic path check for each new fixed combination. No optimizer, data or checkpoints."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_stage100_controls import arguments, train
from model.module_controls import GROUPED, feature_control
from model.split_kernel import patient_references, solve_pair


def test_registered_groups():
    assert set(GROUPED) == {f'group_{i:03b}' for i in range(7)} | {
        'no_power_path', 'radius_also_power', 'direct_change', 'direct_change_unshared'}
    with pytest.raises(ValueError, match='meridian'):
        arguments(['--module_control', 'group_000'])


@pytest.mark.parametrize('mode', GROUPED)
@torch.no_grad()
def test_group(mode):
    torch.set_num_threads(1)
    train.seed_everything(903, strict=True)
    a, b, c = (bit == '1' for bit in (mode[-3:] if mode.startswith('group_') else '111'))
    if mode == 'direct_change_unshared':
        c = False
    power = b and mode != 'no_power_path'
    wider = mode == 'radius_also_power'
    args = arguments(['--meridian_residual', '--module_control', mode])
    assert train.run_config(args)['module_control'] == mode
    stats = dict(image=dict(scale=9., mean_change=torch.full((128,128), .02).tolist()),
                 sia=dict(mean=[0.,0.], std=[1.,1.], polar_median_magnitude=.35, polar_initial_phase=.2),
                 split_kernel=dict(center=[.1]*34, scale=[1.]*34))
    m = train.build_model(args, stats).eval()
    m.radial_map[2].weight.normal_(0., .05)
    m.phase_map[2].weight.normal_(0., .05)
    bank = torch.randn(16, 34, dtype=torch.float64)
    x = feature_control(bank, mode)
    n = 34 if power else 19 if b else 4
    assert torch.equal(x[:, :n], bank[:, :n]) and not x[:, n:].count_nonzero()
    assert (m.frame(x) is not None) == power
    q = torch.randn(len(bank), 2, dtype=torch.float64)
    m.training_support = x, q
    refs = torch.tensor(patient_references([i//2 for i in range(len(bank))], q)[0])[None]
    assert (refs[0, :2] == 0).all() and (refs[0, 2:-1] == 1).all()
    pre, clinical = torch.rand(1,1,128,128), torch.randn(1,4)
    mask = torch.ones_like(pre, dtype=torch.bool)
    mask[..., :15] = False
    pre *= mask
    current = m.inputs(pre, mask, clinical)
    assert not current[:, n:].count_nonzero()
    mapped, delta = m.transform(current)
    assert torch.equal(mapped[1], current) == (not c)
    assert torch.equal(mapped[0], current[:, :19]) == (not c)
    cond = m.image_condition(pre, clinical, delta)
    assert torch.equal(cond, m.image_condition(pre, clinical, delta + 1)) == (not c)
    assert torch.equal(cond, m.image_condition(1-pre, clinical, delta)) == (not a)
    out = m.train()(pre, pre+.03, sia_vector=q[:1].float(), clinical=clinical,
                    pre_mask=mask, mask=mask, training_reference=refs)
    assert torch.isfinite(out['loss']) and out['loss_power_detail'] > 0
    torch.testing.assert_close(out['loss_image'], out['loss_power_value'] + a*out['loss_power_detail'])
    m.eval()
    m.compile_support()
    if mode in ('direct_change', 'direct_change_unshared'):
        # The source must be the unfiltered coefficient on observed sites.
        base, source, _, _ = m.fields(pre, clinical, mask)
        assert torch.equal(base, pre)
        conditioning = m.image_condition(pre, clinical, delta)
        expected = m.unet.velocity(torch.cat((pre, conditioning), dim=1))[:, :1] * mask
        torch.testing.assert_close(source, expected)
        assert not source[~mask].count_nonzero()
    if wider:
        z = m.transform(x)[0]
        torch.testing.assert_close(m.magnitude_features(z, x), torch.cat([z[0], x[:, 19:]], dim=1))
        old_r, old_d = solve_pair(z, q, None, frame=m.frame(x))
        assert m.fit_radius.shape[1] == old_r.shape[1]+15
        assert torch.equal(old_d, m.fit_direction)
    assert torch.isfinite(m.sample(pre, clinical, pre_mask=mask)['pred']).all()
    if not c:
        # SIA is a raw ridge and must be independent of both learned maps.
        prev = m.fit_radius.clone(), m.fit_direction.clone()
        m.radial_map[2].bias.add_(3)
        m.phase_map[2].bias.sub_(2)
        m.compile_support()
        assert all(torch.equal(left, right) for left, right in zip(prev, (m.fit_radius, m.fit_direction)))
