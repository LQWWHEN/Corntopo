"""Preoperative posterior curvature and pachymetry for the individual change flow."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dataloader import center_crop
from model.encoder import ConditionEncoder


CHANNELS = ['inverse_posterior_radius_per_mm', 'pachymetry_um']
# The original vertex at [70,70] is [64,64] after the project's 128-pixel crop.
_Y, _X = np.ogrid[-64:64, -64:64]
RINGS = np.floor(np.sqrt(_X**2 + _Y**2) / 5).astype(np.int32)


def read_preoperative_fields(path, expected=None):
    raw = Path(path).read_bytes()
    if expected and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError('Preoperative field bytes differ from their inventory')
    values = np.load(io.BytesIO(raw), allow_pickle=False)
    if (values.shape != (2, 141, 141) or not np.isfinite(values).all() or (values < 0).any()
            or not np.array_equal(values[0] > 0, values[1] > 0)):
        raise ValueError('Expected inverse posterior radius and thickness with common zero-coded gaps')
    fields = np.stack([center_crop(channel) for channel in values]).astype(np.float64)
    return fields, fields[0] > 0


def inventory(args):
    root = Path(args.data_root).parent / 'preop_aux_v1'
    split = Path(args.split_file) if args.split_file else Path(args.data_root) / 'patient_10fold_splits.json'
    raw = (root / 'manifest.json').read_bytes()
    meta = json.loads(raw)
    if (meta['schema'] != 'preop_aux_v1' or meta['channels'] != CHANNELS or meta['missing'] != 0
            or meta['workbook'] != hashlib.sha256(Path(args.excel_path).read_bytes()).hexdigest()
            or meta['split'] != hashlib.sha256(split.read_bytes()).hexdigest()):
        raise ValueError('Preoperative inventory does not match the paired workbook and patient split')
    return root, meta['sha256'], hashlib.sha256(raw).hexdigest()


def fit_tomography(args, training_labels):
    """Use training pixels in each physical channel, leaving FRONT scoring units unchanged."""
    root, hashes, pin = inventory(args)
    total = np.zeros(2)
    squares = np.zeros(2)
    count = 0
    for label in training_labels:
        name = f'{label}_pre.npy'
        fields, valid = read_preoperative_fields(root / name, hashes[name])
        total += fields[:, valid].sum(1)
        squares += np.square(fields[:, valid]).sum(1)
        count += int(valid.sum())
    if not count:
        raise ValueError('No valid training tomography pixels')
    mean = total / count
    variance = squares / count - mean**2
    if not (variance > 0).all():
        raise ValueError('Degenerate training tomography channel')
    return dict(mean=mean.tolist(), std=np.sqrt(variance).tolist(), channels=CHANNELS,
                inventory_sha256=pin, fit_on='train_pre_valid_pixels')


def encode_fields(path, stats, mode, front_mask, expected=None):
    """Read one scan. Ring averages use only the same eye's measured locations."""
    fields, valid = read_preoperative_fields(path, expected)
    valid &= np.asarray(front_mask, dtype=bool).reshape(128, 128)
    out = np.zeros((3, 128, 128), dtype=np.float32)
    out[0] = valid
    if mode == 'support' or not valid.any():
        return torch.from_numpy(out)
    z = (fields[:, valid] - np.asarray(stats['mean'])[:, None]) / np.asarray(stats['std'])[:, None]
    if mode == 'rings':
        bins = RINGS[valid]
        counts = np.bincount(bins)
        z = np.stack([np.bincount(bins, weights=v)[bins] / counts[bins] for v in z])
    elif mode != 'full':
        raise ValueError('Unknown tomography input')
    out[1:, valid] = z
    return torch.from_numpy(out)


class AttachTomography:
    def __init__(self, args, stats):
        self.root, self.hashes, pin = inventory(args)
        if pin != stats['inventory_sha256']:
            raise ValueError('The preoperative field inventory changed after training')
        self.stats = stats
        self.mode = args.tomography

    def __call__(self, sample):
        name = f"{sample['label']}_pre.npy"
        sample['tomography'] = encode_fields(self.root / name, self.stats, self.mode,
                                             sample['mask_pre'], self.hashes[name])
        return sample


class ThreeFieldLift(nn.Module):
    """Local low-rank products of FRONT, posterior shape and thickness features."""
    def __init__(self, front, rank=16):
        super().__init__()
        self.front = front
        self.shape = nn.Conv2d(1, rank, 3, padding=1, bias=False)
        self.curvature = nn.Conv2d(1, rank, 3, padding=1, bias=False)
        self.thickness = nn.Conv2d(1, rank, 3, padding=1, bias=False)
        self.mix = nn.Conv2d(1 + rank*3, front.out_channels, 1, bias=False)

    def forward(self, packed):
        front, mask, posterior, thickness = packed.chunk(4, dim=1)
        f = self.shape(front).tanh()
        b = self.curvature(posterior * mask).tanh()
        p = self.thickness(thickness * mask).tanh()
        # Identical parameters in all arms. Absence of both fields leaves the support term.
        interactions = torch.cat([mask, b*(1 + f), p*(1 + f), b*p*(1 + f)], dim=1)
        return self.front(front) + mask * self.mix(interactions)


class TomographyEncoder(ConditionEncoder):
    def __init__(self):
        super().__init__()
        self.in_conv = ThreeFieldLift(self.in_conv)

    def forward(self, pre, tomography):
        return super().forward(torch.cat([pre, tomography], dim=1))
