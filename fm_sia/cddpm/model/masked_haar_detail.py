"""Matched coarse-conditional detail heads on the native preoperative support."""

import torch
from torch import nn
from neuralop.models import FNO

from model.masked_haar import expand_coarse, haar_analysis, project_off_coarse, synthesize_level
from model.no import OperatorModule


LEVELS = 3
SUPPORT_CHANNELS = 7  # Top, bottom and vertical input details plus the four child counts.
NATIVE_CHANNELS = 3  # Preoperative FRONT and the two within-block coordinates.


def _repeat_cells(values, scale):
    return values.repeat_interleave(scale, dim=-2).repeat_interleave(scale, dim=-1)


def _level_features(band, geometry):
    counts = torch.cat(geometry.children, dim=1).to(dtype=band.dtype) / geometry.child_capacity
    return torch.cat((band[:, 0], counts), dim=1)


def _check_inputs(pre_norm, coarse_mean_D, coarse_features, support, feature_channels):
    if (len(support.levels) != LEVELS or pre_norm.shape != support.pre_mask.shape
            or coarse_mean_D.shape != support.coarse_count.shape
            or coarse_features.shape != (len(pre_norm), feature_channels, *coarse_mean_D.shape[-2:])):
        raise ValueError('Expected one aligned preoperative image, prediction and shared features on a three-level Haar tree')


def _block_coordinates(pre_norm, block):
    batch, _, height, width = pre_norm.shape
    x = torch.arange(width, device=pre_norm.device).remainder(block).to(pre_norm.dtype)
    y = torch.arange(height, device=pre_norm.device).remainder(block).to(pre_norm.dtype)
    x = (2 * x / (block - 1) - 1).view(1, 1, 1, width).expand(batch, 1, height, width)
    y = (1 - 2 * y / (block - 1)).view(1, 1, height, 1).expand(batch, 1, height, width)
    return x, y


def _zero_readout(in_channels, out_channels):
    readout = nn.Conv2d(in_channels, out_channels, 1)
    nn.init.zeros_(readout.weight)
    nn.init.zeros_(readout.bias)
    return readout


class _RefinementLevel(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.hidden = nn.Sequential(
            nn.Conv2d(width + 1 + SUPPORT_CHANNELS, width, 1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
        )
        self.readout = _zero_readout(width, 3)

    def forward(self, condition, parent_mask):
        hidden = self.hidden(torch.where(parent_mask, condition, 0.))
        hidden = torch.where(parent_mask, hidden, 0.)
        return hidden, self.readout(hidden).unsqueeze(1)


class HaarDetailRefiner(nn.Module):
    """Predict supported coefficients from coarse to fine and return only physical detail."""

    def __init__(self, feature_channels=32, hidden_channels=16):
        super().__init__()
        self.feature_channels = feature_channels
        self.lift = nn.Conv2d(feature_channels, hidden_channels, 1)
        self.refiners = nn.ModuleList(_RefinementLevel(hidden_channels) for _ in range(LEVELS))

    def forward(self, pre_norm, coarse_mean_D, coarse_features, support):
        _check_inputs(pre_norm, coarse_mean_D, coarse_features, support, self.feature_channels)
        pre_bands = haar_analysis(pre_norm, support).details
        hidden = self.lift(torch.where(support.coarse_count > 0, coarse_features, 0.))
        reference_mean = coarse_mean_D
        predicted_detail = torch.zeros_like(coarse_mean_D)
        for index, (refiner, geometry, pre_band) in enumerate(
                zip(self.refiners, reversed(support.levels), reversed(pre_bands), strict=True)):
            weight = geometry.count.clamp_min(1).to(dtype=predicted_detail.dtype).sqrt()
            parent_mean = reference_mean + predicted_detail / weight
            condition = torch.cat((hidden, parent_mean, _level_features(pre_band, geometry)), dim=1)
            hidden, details = refiner(condition, geometry.count > 0)
            predicted_detail = synthesize_level(predicted_detail, details, geometry)
            if index < LEVELS - 1:
                reference_mean = _repeat_cells(reference_mean, 2)
                hidden = _repeat_cells(hidden, 2)
        return predicted_detail


class ProjectedDenseDetailRefiner(OperatorModule):
    """Predict native-grid detail with the same condition and remove its coarse projection."""

    def __init__(self, feature_channels=32, hidden_channels=8, modes=(10, 10)):
        super().__init__()
        self.feature_channels = feature_channels
        self.operator = FNO(
            n_modes=modes, in_channels=feature_channels + 1 + LEVELS * SUPPORT_CHANNELS + NATIVE_CHANNELS,
            hidden_channels=hidden_channels, out_channels=hidden_channels, n_layers=2,
            positional_embedding=None, domain_padding=0,
        )
        self.readout = _zero_readout(hidden_channels, 1)

    def forward(self, pre_norm, coarse_mean_D, coarse_features, support):
        _check_inputs(pre_norm, coarse_mean_D, coarse_features, support, self.feature_channels)
        pre_bands = haar_analysis(pre_norm, support).details
        fields = [expand_coarse(coarse_features, support), expand_coarse(coarse_mean_D, support)]
        for index in reversed(range(LEVELS)):
            features = _level_features(pre_bands[index], support.levels[index])
            fields.append(_repeat_cells(features, 2 ** (index + 1)))
        # The broadcast bands do not identify individual leaves in a regular tile.
        fields.extend((pre_norm, *_block_coordinates(pre_norm, support.block_size)))
        condition = torch.where(support.pre_mask, torch.cat(fields, dim=1), 0.)
        predicted_detail = self.readout(self.operator(condition))
        return project_off_coarse(predicted_detail, support)
