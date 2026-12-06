"""Score paired power maps with LPIPS and FID on a single fold."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from threadpoolctl import threadpool_limits
import torch


CROP_SIZE = 64
ALEXNET_WEIGHTS = 'alexnet-owt-7be5be79.pth'
INCEPTION_WEIGHTS = 'weights-inception-2015-12-05-6726825d.pth'
PUBLIC_WEIGHT_HASHES = {
    ALEXNET_WEIGHTS: '7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02',
    INCEPTION_WEIGHTS: '6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2',
}


def center_crop(array):
    height, width = array.shape[-2:]
    if min(height, width) < CROP_SIZE:
        raise ValueError('Power maps must be at least 64 by 64 pixels')
    top, left = (height - CROP_SIZE) // 2, (width - CROP_SIZE) // 2
    return array[..., top:top + CROP_SIZE, left:left + CROP_SIZE]


def center_patches(images, nearest_grids, minimum_D, scale_D):
    """Fill on the native grid, then normalize in the input dtype and cast to float32."""
    patches = []
    for image, grid in zip(images, nearest_grids, strict=True):
        filled = image[tuple(grid)]
        normalized = ((filled - minimum_D) / scale_D).astype(np.float32)
        patches.append(torch.from_numpy(center_crop(normalized))[None, None])
    if not all(torch.isfinite(patch).all() for patch in patches):
        raise ValueError('A filled central crop has nonfinite power')
    clipped = sum(int(((patch < 0) | (patch > 1)).sum()) for patch in patches)
    return torch.cat(patches), clipped


def prepare_fold(prediction_D, target_D, common_mask, minimum_D, scale_D):
    """Use the same native nearest-pixel indices for both images in each pair."""
    prediction_D, target_D, common_mask = map(np.asarray, (prediction_D, target_D, common_mask))
    if (prediction_D.ndim != 3 or prediction_D.shape != target_D.shape
            or common_mask.shape != target_D.shape or common_mask.dtype != np.bool_):
        raise ValueError('Expected matching [N, H, W] power maps and a boolean mask')
    if (len(target_D) < 2 or prediction_D.dtype.kind != 'f' or target_D.dtype.kind != 'f'
            or not np.isfinite(minimum_D) or not np.isfinite(scale_D) or scale_D <= 0):
        raise ValueError('Expected at least two floating-point pairs and a finite positive fold scale')
    central_mask = center_crop(common_mask)
    if not common_mask.any(axis=(1, 2)).all():
        raise ValueError('Each pair requires a nonempty common mask on the native grid')
    grids = [distance_transform_edt(~mask, return_distances=False, return_indices=True) for mask in common_mask]
    prediction, prediction_clipped = center_patches(prediction_D, grids, minimum_D, scale_D)
    target, target_clipped = center_patches(target_D, grids, minimum_D, scale_D)
    coverage = dict(cases=len(target_D), center_pixels=int(central_mask.size),
                    common_center_pixels=int(central_mask.sum()),
                    complete_center_eyes=int(central_mask.all(axis=(1, 2)).sum()),
                    nearest_filled_pixels=int((~central_mask).sum()),
                    target_clipped_pixels=target_clipped, prediction_clipped_pixels=prediction_clipped)
    return prediction, target, coverage


def lpips_input(patches):
    return patches.clamp(0, 1).repeat(1, 3, 1, 1) * 2 - 1


def fid_input(patches):
    return patches.clamp(0, 1).mul(255).round().to(torch.uint8).repeat(1, 3, 1, 1)


@torch.inference_mode()
def paired_lpips(network, prediction, target):
    values = []
    for p, y in zip(prediction.split(24), target.split(24), strict=True):
        values.extend(network(lpips_input(p), lpips_input(y)).cpu().flatten().tolist())
    return float(np.mean(values))


@torch.inference_mode()
def fid_features(network, patches):
    images = fid_input(patches)
    return torch.cat([network(batch)[0].cpu() for batch in images.split(16)]).numpy().astype(np.float64)


def frechet_distance(first, second):
    """Compute the sample FID using the nuclear norm of the cross-Gram matrix."""
    first, second = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    if (first.ndim != 2 or second.ndim != 2 or first.shape[1] != second.shape[1]
            or not first.shape[1] or min(len(first), len(second)) < 2
            or not np.isfinite(first).all() or not np.isfinite(second).all()):
        raise ValueError('Expected finite feature matrices with at least two rows and shared feature width')
    first_mean, second_mean = first.mean(axis=0), second.mean(axis=0)
    first = (first - first_mean) / np.sqrt(len(first) - 1)
    second = (second - second_mean) / np.sqrt(len(second) - 1)
    cross_trace = np.linalg.svd(first @ second.T, compute_uv=False).sum()
    distance = (np.square(first_mean - second_mean).sum() + np.square(first).sum()
                + np.square(second).sum() - 2 * cross_trace)
    return float(max(distance, 0.0))


def score_fold(prediction_D, target_D, common_mask, minimum_D, scale_D, alex, inception):
    prediction, target, coverage = prepare_fold(prediction_D, target_D, common_mask, minimum_D, scale_D)
    target_features = fid_features(inception, target)
    fid_2048 = frechet_distance(fid_features(inception, prediction), target_features)
    lpips_alex = paired_lpips(alex, prediction, target)
    if not np.isfinite([lpips_alex, fid_2048]).all() or min(lpips_alex, fid_2048) < 0:
        raise ValueError('Feature scores must be finite and nonnegative')
    return dict(lpips_alex=lpips_alex, fid_2048=fid_2048, **coverage)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def pretrained_extractors():
    """Read the canonical pretrained weights already in the local PyTorch cache."""
    if version('lpips') != '0.1.4' or version('torch-fidelity') != '0.4.0':
        raise ValueError('Use lpips==0.1.4 and torch-fidelity==0.4.0 for this protocol')
    from lpips import LPIPS
    from torch_fidelity import FeatureExtractorInceptionV3

    directory = Path(torch.hub.get_dir()) / 'checkpoints'
    for filename, expected in PUBLIC_WEIGHT_HASHES.items():
        path = directory / filename
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f'The PyTorch cache requires the canonical pretrained weights file {filename}')
    alex = LPIPS(net='alex', version='0.1', verbose=False).eval()
    inception = FeatureExtractorInceptionV3(
        'inception-v3-compat', ['2048'],
        feature_extractor_weights_path=str(directory / INCEPTION_WEIGHTS), verbose=False).eval()
    return alex, inception


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arrays', type=Path, help='NPZ with prediction_D, target_D, common_mask, minimum_D, scale_D')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with np.load(args.arrays, allow_pickle=False) as arrays, threadpool_limits(limits=1):
        prediction = arrays['prediction_D']
        target = arrays['target_D']
        common = arrays['common_mask']
        minimum, scale = (float(arrays[key].item()) for key in ('minimum_D', 'scale_D'))
        alex, inception = pretrained_extractors()
        result = score_fold(prediction, target, common, minimum, scale, alex, inception)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
