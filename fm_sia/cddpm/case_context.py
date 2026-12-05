"""Training-fold sufficient statistics for patient-conditioned change references."""
from collections import defaultdict
from dataclasses import dataclass
import hashlib

import numpy as np
import torch

from dataloader import numeric_features, read_raw_map
from patient_cv import _labels_and_groups


MIN_PATIENTS = 24
STABLE_AXIS_D = 0.1
N_KEYS = 8
CASE_FIELDS = [
    'pre_age_years',
    'pre_GENERAL DATA_Cornea Front Astig',
    'pre_GENERAL DATA_K Max (Front)',
    'pre_GENERAL DATA_Pachy Min',
]


def check_case_context_args(args):
    if (args.model != 'fm_sia' or args.sia_mode != 'vector' or args.sia_prediction != 'flow'
            or args.image_backbone != 'power_change_fno' or args.mean_change_reference
            or args.input_maps != ['FRONT'] or args.output_maps != ['FRONT'] or args.image_size != 128
            or args.eye_frame != 'native' or args.augmentation != 'none'
            or args.fusion_method != 'film' or args.conditions != CASE_FIELDS
            or args.image_loss_units != 'normalized' or args.reconstruction_domain != 'valid'
            or args.loss_balance != 'fixed' or args.ode_solver != 'euler'
            or args.axis_loss_min_magnitude != STABLE_AXIS_D or args.sia_ref != 1
            or args.eval_samples != 1 or args.use_ema
            or args.preop_vector_source or args.center_sia_by_eye or args.zero_induced_source
            or args.transported_radius or args.subtract_source_velocity
            or args.optical_sia_velocity or args.optical_sia_residual):
        raise ValueError('Case context requires the native four-field FRONT power-change FNO with '
                         'vector SIA, fixed weights, one Euler trajectory and no competing reference')


def spatial_descriptors(image, valid, fill):
    """Four quadrant means and then four valid fractions, in row-major order."""
    h, w = image.shape[-2:]
    image = torch.where(valid, image, 0)
    quadrants = image.reshape(-1, 2, h // 2, 2, w // 2)
    mask = valid.reshape_as(quadrants)
    count = mask.sum(dim=(2, 4)).flatten(1)
    mean = quadrants.sum(dim=(2, 4)).flatten(1) / count.clamp_min(1)
    return torch.cat((torch.where(count > 0, mean, fill), count / (h * w / 4)), dim=1)


def key_features(descriptor, directions):
    response = .5 * torch.tanh(descriptor @ directions.T / (descriptor.shape[-1] ** .5))
    return torch.cat((1 + response, 1 - response), dim=-1)


def context_keys(spatial, clinical, center, spread, directions):
    standardized = (spatial - center) / spread
    descriptor = torch.cat((clinical.to(standardized), standardized), dim=-1).clamp(-3, 3)
    return descriptor, key_features(descriptor, directions)


@dataclass
class TrainingSupport:
    """Private fitting state. Store it as a plain object, outside model buffers."""

    changes: torch.Tensor
    valid: torch.Tensor
    keys: torch.Tensor
    clinical_values: torch.Tensor
    patients: list
    references: dict

    def select(self, patient_indices, device):
        """Return only the excluded patients' eye contributions for this batch."""
        indices = patient_indices.tolist()
        if any(index < 0 or index >= len(self.patients) for index in indices):
            raise ValueError('Training query references a patient outside the training fold')
        groups = [self.patients[index] for index in indices]
        width = max(map(len, groups))
        padding = len(self.keys) - 1
        indices = torch.tensor([group + [padding] * (width - len(group)) for group in groups])
        # The appended row contributes exactly zero to all sums.
        return (self.changes[indices].to(device), self.valid[indices].to(device),
                self.keys[indices].to(device), self.clinical_values[indices].to(device))


@torch.no_grad()
def fit_case_context(args, frame, labels, image_stats, clinical_stats):
    """Compile train-only aggregates and keep the patient-wise exclusions in RAM."""
    _, patient_by_label, _ = _labels_and_groups(frame)
    rows = frame.set_index('label_index').loc[labels]
    clinical_raw = numeric_features(rows, args.conditions).astype(np.float32)
    clinical = ((clinical_raw - np.asarray(clinical_stats['mean'], dtype=np.float32))
                / np.asarray(clinical_stats['std'], dtype=np.float32))
    vectors = torch.from_numpy(numeric_features(rows, args.sia_columns).astype(np.float32)).double()
    magnitude = vectors.norm(dim=1)
    stable = magnitude >= STABLE_AXIS_D
    direction = torch.where(stable[:, None], vectors / magnitude[:, None].clamp_min(1e-8), 0)
    outcomes = torch.cat((magnitude[:, None], direction, stable[:, None]), dim=1)

    maps, pre_masks, changes, valid = [], [], [], []
    by_patient = defaultdict(list)
    for index, label in enumerate(labels):
        pre, pre_valid = read_raw_map(args.data_root, 'FRONT', label, 'pre', args.image_size, args.invalid_zero)
        post, post_valid = read_raw_map(args.data_root, 'FRONT', label, 'post', args.image_size, args.invalid_zero)
        common = pre_valid & post_valid
        change = np.zeros(pre.shape, dtype=np.float32)
        change[common] = post[common] - pre[common]
        normalized = (pre - image_stats['minimum']) / image_stats['scale']
        maps.append(np.where(pre_valid, normalized, 0))
        pre_masks.append(pre_valid)
        changes.append(change)
        valid.append(common)
        by_patient[patient_by_label[label]].append(index)

    maps, pre_masks = torch.from_numpy(np.stack(maps)).double(), torch.from_numpy(np.stack(pre_masks))
    spatial = spatial_descriptors(maps, pre_masks, maps.new_full((4,), float('nan')))
    quadrants = spatial[:, :4]
    measured = torch.isfinite(quadrants)
    fill = torch.where(measured, quadrants, 0).sum(0) / measured.sum(0).clamp_min(1)
    spatial[:, :4] = torch.where(measured, quadrants, fill)
    center = spatial.mean(0)
    spread = spatial.std(0, unbiased=False)
    spread = torch.where(spread < 1e-8, 1, spread)
    rng = np.random.default_rng(42)
    directions = torch.from_numpy(rng.choice([-1., 1.], size=(N_KEYS // 2, clinical.shape[1] + 8)))
    _, keys = context_keys(spatial, torch.from_numpy(clinical), center, spread, directions)

    changes, valid = torch.from_numpy(np.stack(changes)), torch.from_numpy(np.stack(valid))
    groups = list(by_patient.values())
    coverage = torch.stack([valid[group].any(0) for group in groups]).sum(0)
    stable_patients = sum(bool(stable[group].any()) for group in groups)
    shape = (N_KEYS, args.image_size, args.image_size)
    numerator = (keys.T @ changes.flatten(1).double()).reshape(shape)
    denominator = (keys.T @ valid.flatten(1).double()).reshape(shape)
    eligible = coverage >= MIN_PATIENTS
    clinical_sum = keys.T @ outcomes
    if stable_patients < MIN_PATIENTS:
        clinical_sum[:, 1:] = 0
    if len(groups) < MIN_PATIENTS:
        clinical_sum.zero_()
    compiled = dict(numerator=torch.where(eligible, numerator, 0), denominator=torch.where(eligible, denominator, 0),
                    coverage=torch.where(eligible, coverage, 0),
                    clinical_sum=clinical_sum, clinical_count=keys.sum(0),
                    patients=len(groups), stable_patients=stable_patients,
                    spatial_fill=fill, spatial_mean=center, spatial_std=spread, directions=directions)

    refs = {labels[eye]: np.asarray(number, dtype=np.int64)
            for number, group in enumerate(groups) for eye in group}
    support = TrainingSupport(
        torch.cat((changes, torch.zeros_like(changes[:1]))),
        torch.cat((valid, torch.zeros_like(valid[:1]))),
        torch.cat((keys, torch.zeros_like(keys[:1]))),
        torch.cat((outcomes, torch.zeros_like(outcomes[:1]))),
        groups, refs)
    return compiled, support


def case_context_record(compiled):
    """Describe the aggregate without writing spatial arrays to normalization JSON."""
    digest = hashlib.sha256()
    for name, value in sorted(compiled.items()):
        digest.update(name.encode())
        if torch.is_tensor(value):
            digest.update(str((value.dtype, tuple(value.shape))).encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        else:
            digest.update(str(value).encode())
    return dict(sha256=digest.hexdigest(), keys=N_KEYS, min_patients=MIN_PATIENTS,
                patients=compiled['patients'], stable_patients=compiled['stable_patients'],
                supported_pixels=int((compiled['coverage'] >= MIN_PATIENTS).sum()))
