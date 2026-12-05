"""Compare joint rectified flow and direct endpoints inside training fold one."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
import torch


TRAIN_ENTRY = Path(__file__).resolve().parents[2] / 'cddpm'
sys.path.insert(0, str(TRAIN_ENTRY))

from dataloader import fit_image_stats, numeric_features, read_raw_map
from metrics import MetricAccumulator
from model.joint_function_flow import JointFunctionFlow, RANK, _masked_coefficients, fit_function_stats
from patient_cv import _labels_and_groups, _validate_splits


PILOT_EPOCHS = 30


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def prepare_maps(args, frame, labels, scale):
    pre, post, pre_mask, common = [], [], [], []
    for label in labels:
        a, valid_a = read_raw_map(args.data_root, 'FRONT', label, 'pre', 128)
        b, valid_b = read_raw_map(args.data_root, 'FRONT', label, 'post', 128)
        pre.append(np.where(valid_a, (a - scale['minimum']) / scale['scale'], 0.))
        post.append(np.where(valid_b, (b - scale['minimum']) / scale['scale'], 0.))
        pre_mask.append(valid_a)
        common.append(valid_a & valid_b)
    packed = {name: torch.from_numpy(np.stack(values)[:, None]) for name, values in
              [('pre', pre), ('post', post), ('pre_mask', pre_mask), ('common', common)]}
    rows = frame.loc[labels]
    packed['clinical_raw'] = torch.as_tensor(numeric_features(rows, args.conditions), dtype=torch.float32)
    packed['q'] = torch.as_tensor(numeric_features(rows, args.sia_columns), dtype=torch.float32)
    return packed


def fixed_pilot_noise(labels, dimension):
    samples = []
    for label in labels:
        digest = hashlib.sha256(f'2026|0|{label}'.encode()).digest()
        seed = int.from_bytes(digest[:8], 'little') % (2**63 - 1)
        samples.append(torch.randn(dimension, generator=torch.Generator().manual_seed(seed)))
    return torch.stack(samples)


def direct_target(model, condition):
    return model.field(condition.new_zeros((len(condition), model.state_dim)),
                       condition.new_zeros(len(condition)), condition)


def train_control(args, stats, data, target, flow):
    torch.manual_seed(42)
    model = JointFunctionFlow(args, stats)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(42)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=PILOT_EPOCHS)
    loss_history = []
    for _ in range(PILOT_EPOCHS):
        batch_losses = []
        for batch in torch.randperm(len(target), generator=generator).split(8):
            cond = model.encode_preoperative(data['pre'][batch], data['clinical'][batch], data['pre_mask'][batch])
            q = data['q'][batch]
            if flow:
                t = torch.rand(len(batch))
                noise = torch.randn(len(batch), model.state_dim)
                loss = model.latent_losses(cond, target[batch], q, t, noise)['loss']
            else:
                endpoint = direct_target(model, cond)
                error = (endpoint - target[batch]).square()
                loss_sia, loss_axis = model.physical_losses(endpoint, q)
                loss = error[:, :RANK].mean() + error[:, RANK:].mean() + loss_sia + loss_axis
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            batch_losses.append(loss.detach().item())
        scheduler.step()
        loss_history.append(float(np.mean(batch_losses)))
    return model.eval(), loss_history


def geometry_checks(model, train):
    generator = torch.Generator().manual_seed(238)
    latent = torch.randn((3, model.state_dim), generator=generator)
    pre, pre_mask, q = train['pre'][:3], train['pre_mask'][:3], train['q'][:3]
    full = torch.ones_like(pre_mask)
    decoded = model.decode_endpoint(latent, pre, full)
    recovered = model.encode_target(pre, decoded['pred'], decoded['sia_vector'], full)
    original_coefficients = latent[:, :RANK] * model.coefficient_std + model.coefficient_mean
    recovered_coefficients = recovered[:, :RANK] * model.coefficient_std + model.coefficient_mean
    torch.testing.assert_close(recovered_coefficients, original_coefficients / (1 + 1e-3), rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(recovered[:, RANK:], latent[:, RANK:])
    base = model.encode_preoperative(pre, train['clinical'][:3], pre_mask)
    perturbed = model.encode_preoperative(torch.where(pre_mask, pre, 999.), train['clinical'][:3], pre_mask)
    torch.testing.assert_close(base, perturbed, atol=0, rtol=0)
    mask = train['common'][:3]
    init = model.state_dict()
    assert 'basis' in init and 'mean_change' in init
    loss = model(pre, train['post'][:3], q, clinical=train['clinical'][:3], mask=mask, pre_mask=pre_mask,
                 t=torch.tensor([.25, .5, .75]), noise=torch.zeros(3, model.state_dim))['loss']
    assert torch.isfinite(loss)
    return 'training and sampling tensor contracts, masked input and ridge projection pass'


def evaluate(data, output, image_stats):
    metrics = MetricAccumulator(image_stats['scale'])
    metrics.update(output['pred'], data['post'], data['common'], output['sia_vector'], data['q'])
    return {key: value for key, value in metrics.compute().items() if not key.endswith(('_valid', '_full'))}


def compare_skill(data, output, reference, model, mismatch):
    common = data['common'].to(torch.float64)
    truth = data['post'].to(torch.float64) - reference
    estimated = output['pred'].to(torch.float64) - reference
    truth_energy = (truth.square() * common).sum()
    cross_term = (2 * truth * estimated * common).sum() / truth_energy
    pred_energy = (estimated.square() * common).sum() / truth_energy
    latent = output['latent']
    wrong = model.decode_endpoint(latent[mismatch], data['pre'], data['pre_mask'])['pred'] - reference
    shuffled_cross_term = (2 * truth * wrong * common).sum() / truth_energy
    matched_coeff = latent[:, :RANK] * model.coefficient_std + model.coefficient_mean
    truth_coeff = _masked_coefficients(truth.to(data['pre']), data['common'], model.basis)
    bands = {}
    for name, indices in [('modes_1_4', slice(0, 4)), ('modes_5_16', slice(4, 16))]:
        reference_band = truth_coeff[:, indices]
        pred_band = matched_coeff[:, indices]
        bands[name] = {'prediction_to_target_energy': float(pred_band.square().sum() / reference_band.square().sum()),
                       'same_eye_coefficient_inner_product': float((reference_band * pred_band).sum() / reference_band.square().sum())}
    q_ref = model.sia_mean
    q_truth, q_pred = data['q'] - q_ref, output['sia_vector'] - q_ref
    q_energy = q_truth.square().sum()
    return dict(skill=float(cross_term - pred_energy), cross_term=float(cross_term),
                pred_to_target_energy=float(pred_energy), mismatched_cross_term=float(shuffled_cross_term),
                sia_vector_skill=float(1 - (q_truth - q_pred).square().sum() / q_energy),
                sia_vector_cross_term=float(2 * (q_truth * q_pred).sum() / q_energy),
                sia_vector_mismatched_cross_term=float(2 * (q_truth * q_pred[mismatch]).sum() / q_energy),
                bands=bands)


def run(root, reference_config):
    started = time.perf_counter()
    cfg = read(reference_config)
    config = argparse.Namespace(**{**cfg, 'data_root': root, 'lambda_vector': 1., 'lambda_sia': 1., 'lambda_axis': 1.})
    path = root / 'paired_dataset.xlsx'
    if hashlib.sha256(path.read_bytes()).hexdigest() != cfg['excel_sha256']:
        raise ValueError('Dataset does not match frozen source configuration')
    frame = pd.read_excel(path)
    folds = read(root / 'patient_10fold_splits.json')
    labels, groups, fingerprint = _labels_and_groups(frame)
    _validate_splits(folds, labels, groups, fingerprint, 42, 10)
    frame = frame.set_index('label_index')
    outer_train = np.asarray(folds['folds'][0]['train'])
    members = [groups[label] for label in outer_train]
    train_index, held_index = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(outer_train, groups=members))
    train_labels, held_labels = outer_train[train_index], outer_train[held_index]
    assert not ({groups[label] for label in train_labels} & {groups[label] for label in held_labels})
    image_stats = fit_image_stats(config, train_labels)
    core = fit_function_stats(config, train_labels, image_stats)
    print(f'POD fitting complete for {len(train_labels)} records', flush=True)
    train = prepare_maps(config, frame, train_labels, image_stats)
    held = prepare_maps(config, frame, held_labels, image_stats)
    clinical_mean = train['clinical_raw'].mean(0)
    clinical_std = train['clinical_raw'].std(0, correction=0).clamp_min(1e-8)
    for data in (train, held):
        data['clinical'] = (data['clinical_raw'] - clinical_mean) / clinical_std
    stats = dict(function_flow=core, sia=dict(mean=train['q'].mean(0), std=train['q'].std(0, correction=0)))
    initial = JointFunctionFlow(config, stats)
    audit = geometry_checks(initial, train)
    train_target = initial.encode_target(train['pre'], train['post'], train['q'], train['common'])
    results = {}
    for name, flow in [('direct', False), ('joint_flow', True)]:
        model, history = train_control(config, stats, train, train_target, flow)
        results[name] = (model, history)
        print(f'{name} complete', flush=True)
    with torch.no_grad():
        held_groups = np.asarray([groups[label] for label in held_labels])
        rng = np.random.default_rng(619)
        mismatch = rng.permutation(len(held_labels))
        while (held_groups == held_groups[mismatch]).any():
            mismatch = rng.permutation(len(held_labels))
        reference = torch.where(held['pre_mask'], held['pre'] + initial.mean_change, 0.)
        baseline = evaluate(held, dict(pred=reference, sia_vector=initial.sia_mean.expand(len(reference), 2)), image_stats)
        hidden_target = initial.encode_target(held['pre'], held['post'], held['q'], held['common'])
        oracle = initial.decode_endpoint(hidden_target, held['pre'], held['pre_mask'])
        oracle_skill = compare_skill(held, oracle, reference, initial, mismatch)['skill']
        evidence = {}
        for name, (model, history) in results.items():
            if name == 'joint_flow':
                noise = fixed_pilot_noise(held_labels, model.state_dim)
                predicted = model.sample(held['pre'], held['clinical'], noise=noise, pre_mask=held['pre_mask'])
                shifted = model.sample(held['pre'], held['clinical'], noise=torch.zeros_like(noise), pre_mask=held['pre_mask'])
                evidence['joint_flow_zero_start_diagnostic'] = dict(metrics=evaluate(held, shifted, image_stats),
                    paired=compare_skill(held, shifted, reference, model, mismatch))
            else:
                condition = model.encode_preoperative(held['pre'], held['clinical'], held['pre_mask'])
                predicted = model.decode_endpoint(direct_target(model, condition), held['pre'], held['pre_mask'])
            evidence[name] = dict(metrics=evaluate(held, predicted, image_stats),
                                  paired=compare_skill(held, predicted, reference, model, mismatch),
                                  first_loss=history[0], final_loss=history[-1])
    return dict(audit=audit, epochs=PILOT_EPOCHS, image_scale=image_stats['scale'],
                train_pairs=len(train_labels), held_pairs=len(held_labels),
                train_patients=len({groups[label] for label in train_labels}), held_patients=len(set(held_groups)),
                parameter_count=sum(p.numel() for p in initial.parameters()),
                training_pod_energy_fractions=core['training_energy_fraction'], held_pod_oracle_skill=oracle_skill,
                evidence=evidence, baseline=baseline, elapsed_seconds=time.perf_counter() - started,
                official_validation_evaluated=False, official_test_evaluated=False, checkpoints=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--reference-config', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = run(args.data_root, args.reference_config)
    with args.results.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    main()
