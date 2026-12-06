"""Exercise three matched power endpoints through training and frozen prediction APIs."""

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cddpm'))
from case_context import CASE_FIELDS
from dataloader import fit_mean_power_change
from predict import load_checkpoint, predict_case
from test_saved_run import compare_metrics
import train


def make_synthetic_inputs(root):
    raw = root / 'raw' / 'FRONT'
    raw.mkdir(parents=True)
    row, col = np.indices((128, 128), dtype=np.float32)
    x, y = (col - 64) * .1, (64 - row) * .1
    pre_valid = (x*x + y*y < 5.1 ** 2) & ((x - 2)**2 + (y + 1)**2 > .32 ** 2)
    post_valid = pre_valid & (((x + 1) ** 2 + (y - 1.) ** 2) > .25 ** 2)
    pre = 42 + .35*x*x + .25*y*y + .08*x*y + .01*x*x*x + .02*x*y*y
    residual = .2 * x + .10 * y + .075 * x*y + .045 * y*y
    rows = []
    for label, change in enumerate((.2, .8, 3.2)):
        env = dict(zip(CASE_FIELDS, (39. + label, 1. + .1*label, 43. + label, 535. + label)))
        rows.append(dict(label_index=label, delta_front_X=.2+.1*label, delta_front_Y=.4-.2*label, **env))
        np.save(raw / f'{label}_pre.npy', np.where(pre_valid, pre + label, np.nan))
        np.save(raw / f'{label}_post.npy', np.where(post_valid, pre + label + change, np.nan))
    argv = ['--excel_path', 'unused-for-synthetic-inputs', '--data_root', str(root),
            '--mean_change_reference', '--image_backbone', 'power_change_fno', '--fusion_method', 'film',
            '--image_loss_units', 'diopter', '--conditions', *CASE_FIELDS, '--lambda_sia', '1',
            '--save_checkpoints', '--save_predictions', '--validation_only', '--k_folds', '3',
            '--num_workers', '0', '--batch_size', '2', '--sample_steps', '1', '--fno_modes', '12', '12',
            '--fno_hidden_channels', '16', '--fno_layers', '2', '--fno_domain_padding', '0',
            '--strict_determinism']
    return argv, pd.DataFrame(rows), dict(fold=1, train=[0, 1], val=[2], test=[]), torch.from_numpy(residual)


def test_matched_train_and_saved_prediction(tmp_path):
    device = torch.device('cpu')
    torch.set_num_threads(1)
    argv, table, fold, physical_residual = make_synthetic_inputs(tmp_path)
    first_args = train.get_args(argv + ['--transport_power_endpoint', 'transport'])
    assert (first_args.k_folds, first_args.epochs, first_args.best_metric, first_args.eval_samples) == (3, 200, 'MAE', 1)
    assert train.saved_config_value({}, 'transport_power_endpoint') == 'none'
    for extra in (['--eval_samples', '2'], ['--best_metric', 'SIA_MAE'], ['--fno_hidden_channels', '32']):
        with pytest.raises(ValueError, match='Transport power endpoint'):
            train.get_args(argv + ['--transport_power_endpoint', 'transport', *extra])

    train_labels = fold['train']
    image = train.fit_image_stats(first_args, train_labels)
    image['mean_change'] = fit_mean_power_change(first_args, train_labels, image['scale'])
    stats = dict(image=image, clinical=train.feature_stats(table, train_labels, first_args.conditions),
                 sia=train.fit_sia_stats(first_args, table, train_labels))
    train_loader = train.make_loader(train.make_dataset(first_args, table, train_labels, stats, training=True),
                                    first_args, device)
    batch = next(iter(train_loader))
    valid = batch['mask_pre'].bool()
    common = valid & batch['mask_post'].bool()
    change = torch.tensor(image['mean_change'])
    torch.testing.assert_close(change[common[0, 0]], torch.full_like(change[common[0, 0]], .5 / image['scale']),
                               rtol=1e-5, atol=1e-6)
    reference = torch.where(valid, batch['input'] + change, 0.)
    batch['target'] = torch.where(common, reference + physical_residual / image['scale'], torch.nan)
    expected_image_mse = physical_residual.expand_as(common)[common].square().mean()
    expected_sia_mse = batch['sia_vector'].square().mean()

    measurements, raw_outputs = {}, {}
    initial_weights = None
    for method in ('transport', 'linear', 'additive'):
        args = train.get_args(argv + ['--transport_power_endpoint', method])
        train.seed_everything(88, strict=True)
        model = train.build_model(args, stats)
        assert train.build_task_balancer(args, model, device) is None
        if initial_weights is None:
            initial_weights = train.cpu_weight_snapshot(model)
        else:
            assert initial_weights.keys() == model.state_dict().keys()
            for name, value in model.state_dict().items():
                torch.testing.assert_close(initial_weights[name], value, rtol=0., atol=0.)
        point = train.sample_batch(model.eval(), batch, args, device)
        torch.testing.assert_close(point['pred'], reference, rtol=0., atol=0.)
        assert torch.count_nonzero(point['sia_vector']) == 0

        model.train()
        start = time.perf_counter()
        loss = train.forward_batch(model, batch, device)
        forward_seconds = time.perf_counter() - start
        torch.testing.assert_close(loss['loss_image'], expected_image_mse)
        torch.testing.assert_close(loss['loss_sia'], expected_sia_mse)
        torch.testing.assert_close(loss['loss'], expected_image_mse + expected_sia_mse)
        start = time.perf_counter()
        loss['loss'].backward()
        backward_seconds = time.perf_counter() - start
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        six_gradient = model.condition.coefficients.bias.grad
        assert torch.count_nonzero(six_gradient) == 6
        assert torch.count_nonzero(model.condition.source.weight.grad)
        assert torch.count_nonzero(model.condition.sia.bias.grad)

        # Set known readouts without taking an optimizer step, then exercise actual save and readback.
        with torch.no_grad():
            model.condition.coefficients.bias.copy_(torch.tensor([.075, -.060, .035, .020, -.012, .008]))
            model.condition.source.bias.fill_(.16)
            model.condition.sia.bias.copy_(torch.tensor([0., -2.]))
        dest = tmp_path / method
        dest.mkdir()
        val_data = train.make_dataset(args, table, fold['val'], stats)
        val_loader = train.make_loader(val_data, args, device)
        original = train.evaluate(model.eval(), val_loader, device, args, stats, partition='val')
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        checkpoint = dest / 'best_image.pth'
        payload = train.checkpoint_payload(args, fold, stats, model, None, optimizer, scheduler, 0,
                                           {'MAE': original['MAE']}, torch.Generator().manual_seed(args.seed))
        train.torch_save_atomic(payload, checkpoint)
        try:
            restored, saved_args, saved_stats, device = load_checkpoint(checkpoint, 'cpu', cpu_threads=1)
            assert saved_args.transport_power_endpoint == restored.endpoint_kind == method
            measured = train.evaluate(restored, val_loader, device, saved_args, saved_stats, dest / 'val', partition='val')
            compare_metrics(original, measured)
            metadata = json.loads((dest / 'val' / 'evaluation.json').read_text(encoding='utf-8'))
            expected_steps = 8 if method == 'transport' else 0
            assert (metadata['transport_power_endpoint'], metadata['spatial_transport_steps'], metadata['eval_samples']
                    ) == (method, expected_steps, 1)
            pre_path = tmp_path / 'raw' / 'FRONT' / '2_pre.npy'
            values = table.loc[table.label_index == 2, CASE_FIELDS].iloc[0].tolist()
            record, arrays = predict_case(restored, saved_args, saved_stats, device, pre_path, values)
            assert (record['transport_power_endpoint'], record['pred_SIA_D'], record['pred_axis_deg']
                    ) == (method, 2., 135.)
            np.testing.assert_allclose(arrays['post_prediction_raw'], np.load(dest / 'val' / '000000_pred_raw.npy'),
                                       equal_nan=True)
            raw_outputs[method] = arrays['post_prediction_raw']
            with pytest.raises(ValueError, match='one deterministic endpoint'):
                predict_case(restored, saved_args, saved_stats, device, pre_path, values, samples=2)
        finally:
            checkpoint.unlink()

        parameters = tuple(model.parameters())
        measurements[method] = dict(
            parameter_elements=sum(p.numel() for p in parameters),
            trainable_real_scalars=sum(p.numel() * (2 if p.is_complex() else 1) for p in parameters if p.requires_grad),
            forward_seconds=forward_seconds, backward_seconds=backward_seconds,
            zero_coefficient_bias_grad=six_gradient.tolist(),
            reloaded_metrics=len(measured), spatial_transport_steps=expected_steps,
        )

    assert len({row['trainable_real_scalars'] for row in measurements.values()}) == 1
    differences = {f'{a}_vs_{b}': float(np.nanmax(np.abs(raw_outputs[a] - raw_outputs[b])))
                   for a, b in (('transport', 'linear'), ('transport', 'additive'), ('linear', 'additive'))}
    assert min(differences.values()) > 1e-5
    print('transport_endpoint_cpu_audit ' + json.dumps(
        dict(status='passed', synthetic_only=True, training_steps=0, torch=torch.__version__,
             threads=torch.get_num_threads(), device=device.type, batch_shape=list(batch['input'].shape),
             point_pair_max_difference_D=differences, arms=measurements), allow_nan=False))
