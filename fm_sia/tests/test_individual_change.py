"""Check reference fitting, the transported target and frozen 066 inference."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cddpm'))
from dataloader import fit_mean_power_change
from model.fm_common import masked_mse
from predict import load_checkpoint
from train import PIPELINE_VERSION, build_model, get_args, sample_batch


def test_fold_mean_uses_only_training_pairs(tmp_path):
    folder = tmp_path / 'raw' / 'FRONT'
    folder.mkdir(parents=True)
    for label, pre, post in [(1, [[2, 3], [4, np.nan]], [[4, 1], [5, 8]]),
                             (2, [[4, 1], [4, 1]], [[8, np.nan], [3, np.nan]]),
                             (3, [[2, 3], [4, 1]], [[100, 100], [100, 100]])]:
        for phase, values in [('pre', pre), ('post', post)]:
            np.save(folder / f'{label}_{phase}.npy', values)
    args = SimpleNamespace(data_root=tmp_path, image_size=2, invalid_zero=False)
    np.testing.assert_array_equal(fit_mean_power_change(args, [1, 2], 2.), [[1.5, -1.], [0., 0.]])


def test_residual_transport_and_checkpoint(tmp_path):
    torch.set_num_threads(1)
    args = get_args(['--excel_path', 'unused', '--data_root', 'unused', '--sia_prediction', 'polar_direct',
                     '--conditions', 'pre_age_years', '--fusion_method', 'film', '--lambda_sia', '1',
                     '--sample_steps', '2', '--image_backbone', 'power_change_fno', '--mean_change_reference',
                     '--fno_modes', '6', '6', '--fno_hidden_channels', '8', '--fno_layers', '2'])
    reference = torch.linspace(-.2, .2, 32 * 32).reshape(32, 32)
    stats = {'image': {'scale': 20., 'mean_change': reference.tolist()},
             'sia': {'mean': [.2, .3], 'std': [.5, .6], 'polar_median_magnitude': .5, 'polar_initial_phase': .4}}
    model = build_model(args, stats).eval()
    pre = torch.rand(1, 1, 32, 32)
    post = torch.rand_like(pre)
    mask = torch.ones_like(pre)
    mask[..., :3, :] = 0
    batch = dict(input=pre, condition=torch.tensor([[.5]]), label=[1], mask_pre=mask)
    calls = []
    hook = model.unet.register_forward_hook(lambda _, inputs, output: calls.append((inputs[0], output)))
    try:
        out = model(pre, post, torch.tensor([[.3, .4]]), clinical=batch['condition'],
                    mask=mask, pre_mask=mask, t=torch.tensor([.25]))
        residual = post - pre - mask * reference
        torch.testing.assert_close(calls[0][0], .25 * residual)
        torch.testing.assert_close(out['loss_image'], masked_mse(calls[0][1], residual, mask))
        out['loss'].backward()
        assert model.sia_readout[-1].weight.grad.abs().sum() > 0
        calls.clear()
        prediction = sample_batch(model, batch, args, 'cpu')
        torch.testing.assert_close(calls[0][0], torch.zeros_like(pre))
        torch.testing.assert_close(calls[1][0], calls[0][1] / 2)
        torch.testing.assert_close(prediction['pred'], pre + mask * reference + (calls[0][1] + calls[1][1]) / 2)
    finally:
        hook.remove()
    ckpt = tmp_path / 'selected.pth'
    try:
        torch.save(dict(pipeline_version=PIPELINE_VERSION, config=vars(args), stats=stats,
                        model=model.state_dict(), ema=None), ckpt)
        restored, _, _, _ = load_checkpoint(ckpt, 'cpu')
        torch.testing.assert_close(restored.state_dict(), model.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(restored.mean_change, model.mean_change, atol=0, rtol=0)
        recovered = sample_batch(restored, batch, args, 'cpu')
        for key in ('pred', 'sia', 'sia_vector'):
            torch.testing.assert_close(recovered[key], prediction[key], atol=5e-7, rtol=1e-6)
    finally:
        ckpt.unlink(missing_ok=True)
