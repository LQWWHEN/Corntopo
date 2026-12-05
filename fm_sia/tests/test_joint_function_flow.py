"""Check that one selected joint latent model reconstructs all three outputs."""
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cddpm'))
from model.fm_sia import fixed_sia_noise
from predict import load_checkpoint
from train import (PIPELINE_VERSION, build_model, forward_batch, get_args,
                   normalization_record, sample_batch)


def test_joint_function_transport(tmp_path):
    torch.set_num_threads(1)
    args = get_args(['--excel_path', 'unused', '--data_root', 'unused',
                     '--image_backbone', 'joint_function_flow', '--fusion_method', 'concat',
                     '--conditions', 'pre_age_years', '--reconstruction_domain', 'valid',
                     '--lambda_sia', '1', '--sample_steps', '3'])
    from model.joint_function_flow import fit_function_stats

    torch.manual_seed(67)
    rng = np.random.default_rng(67)
    folder = tmp_path / 'raw' / 'FRONT'
    folder.mkdir(parents=True)
    args.data_root = str(tmp_path)
    labels = list(range(20))
    for label in labels + [25]:
        pre = rng.normal(40., 1., (128, 128)).astype('float32')
        post = pre + rng.normal(.2, .5, pre.shape)
        post[:4, :4] = np.nan
        np.save(folder / f'{label}_pre.npy', pre)
        np.save(folder / f'{label}_post.npy', post)
    stats = dict(image={'scale': 8.}, sia={'mean': [.1, .2], 'std': [.4, .6]})
    stats['function_flow'] = fit_function_stats(args, labels, stats['image'])
    receipt = normalization_record(stats)
    assert len(receipt['function_flow']['sha256']) == 64 and 'basis' not in receipt['function_flow']
    basis = torch.tensor(stats['function_flow']['basis'])
    torch.testing.assert_close(basis @ basis.T, torch.eye(16), atol=3e-6, rtol=3e-6)
    assert torch.count_nonzero(basis.reshape(16, 128, 128)[:, :4, :4]) == 0
    model = build_model(args, stats)
    pre = torch.randn(2, 1, 128, 128)
    mask = torch.ones_like(pre)
    mask[..., :4, :4] = 0
    batch = dict(input=pre, target=pre + .1, sia_vector=torch.tensor([[.3, -.1], [.1, .2]]),
                 mask_pre=mask, mask_post=mask, condition=torch.zeros(2, 1), label=[90, 91])
    output = forward_batch(model, batch, 'cpu')
    output['loss'].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    noise = fixed_sia_noise(batch['label'], args.eval_seed, state_dim=18)
    torch.testing.assert_close(noise[1], fixed_sia_noise([91], args.eval_seed, state_dim=18)[0])
    model.eval()
    predicted = sample_batch(model, batch, args, 'cpu')
    cond = model.encode_preoperative(pre, batch['condition'], mask)
    state = noise
    for step in range(3):
        state = state + model.field(state, torch.full((2,), step / 3), cond) / 3
    direct = model.decode_endpoint(state, pre, mask)
    for key in ('pred', 'sia_vector', 'sia'):
        torch.testing.assert_close(direct[key], predicted[key])
    torch.testing.assert_close(predicted['sia'], predicted['sia_vector'].norm(dim=1))
    assert torch.count_nonzero(predicted['pred'][mask == 0]) == 0
    ckpt = tmp_path / 'selected.pth'
    try:
        torch.save(dict(pipeline_version=PIPELINE_VERSION, config=vars(args), stats=stats,
                        model=model.state_dict(), ema=None), ckpt)
        restored, _, recovered_stats, _ = load_checkpoint(ckpt)
        assert normalization_record(recovered_stats) == receipt
        recovered = sample_batch(restored, batch, args, 'cpu')
        for key in ('pred', 'sia_vector', 'sia'):
            torch.testing.assert_close(recovered[key], predicted[key], atol=1e-6, rtol=1e-6)
    finally:
        ckpt.unlink(missing_ok=True)
