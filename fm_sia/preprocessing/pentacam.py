"""Fixed 9 mm numerical corneal power preprocessing for training and inference.

Input is a vertex-centred FRONT power map in D, never an RGB report. Each call
uses one map only. Observed values win exactly; only missing sites are estimated.
No model parameters, outcome labels or population statistics are involved.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


RADIUS = 45  # 4.5 mm at 0.1 mm per sample
SIGMA = 2.0  # 0.20 mm
VERSION = "pentacam_style_9mm_v1"
AXIS = np.arange(-RADIUS, RADIUS + 1)
CIRCLE = AXIS[:, None] ** 2 + AXIS[None, :] ** 2 <= RADIUS**2
GAUSSIAN = np.exp(-0.5 * ((AXIS[:, None] - AXIS[None, :]) / SIGMA)**2)


def region(shape):
    """The 128 crop starts at row and column 6 of the native 141 map."""
    if tuple(shape) not in ((141, 141), (128, 128)):
        raise ValueError("Expected a native 141 grid or its registered 128 centre crop")
    center = 70 if shape[0] == 141 else 64
    return (slice(center - RADIUS, center + RADIUS + 1),) * 2


def aperture(shape):
    mask = np.zeros(shape, bool)
    mask[region(shape)] = CIRCLE
    return mask


def complete_power(power_d):
    """Return a complete disk (NaN outside) and a separate original-support mask.

    Normalized convolution uses only original finite cells within the disk.
    The separable kernel spans the disk without a hard distance cut-off.
    """
    a = np.asarray(power_d)
    roi = region(a.shape)
    y = a[roi].astype(np.float64)
    known = np.isfinite(y) & CIRCLE
    if not known.any():
        raise ValueError("No finite power measurements inside the 9 mm disk")
    missing = CIRCLE & ~known
    if missing.any():
        signal = np.where(known, y, 0.)
        both = np.stack([signal, known.astype(np.float64)])
        num, den = GAUSSIAN @ both @ GAUSSIAN.T
        normal = missing & (den > 1e-200)
        y[normal] = num[normal] / den[normal]
        # The same Gaussian ratio with an exponent shift for very remote holes.
        if np.any(missing & ~normal):
            points = np.argwhere(known)
            for ij in np.argwhere(missing & ~normal):
                d2 = np.sum((points - ij)**2, axis=1)
                weights = np.exp(-(d2 - d2.min()) / (2 * SIGMA**2))
                y[tuple(ij)] = np.average(signal[known], weights=weights)
    out = np.full(a.shape, np.nan, dtype=np.result_type(a.dtype, np.float32))
    out[roi] = np.where(CIRCLE, y, np.nan)
    observed = np.zeros(a.shape, bool)
    observed[roi] = known
    return out, observed


def build_dataset(source, output, split_file):
    """Create an independent data root. Do not overwrite the source or prior results."""
    source, output, split_file = map(Path, (source, output, split_file))
    source = source.resolve()
    output = output.resolve()
    if source == output or source in output.parents:
        raise ValueError("Choose a new output root outside the source dataset")
    split = json.loads(split_file.read_bytes())["folds"][0]
    labels = sorted(key for part in ("train", "val", "test") for key in split[part])
    if not labels or len(labels) != len(set(labels)):
        raise ValueError("The first patient fold must partition the cohort")
    output.mkdir(parents=True, exist_ok=False)
    for sub in ("raw", "observed"):
        (output/sub/"FRONT").mkdir(parents=True)
    before, after = sha256(), sha256()
    summary = {}
    for phase in ("pre", "post"):
        counts = []
        for key in labels:
            name = f"{key}_{phase}.npy"
            if Path(name).name != name:
                raise ValueError("Expected a simple map key")
            src = source/"raw"/"FRONT"/name
            a = np.load(src, allow_pickle=False)
            if a.shape != (141, 141):
                raise ValueError("Build from native maps; use complete_power for cropped inference")
            field, observed = complete_power(a)
            if not (np.array_equal(np.isfinite(field), aperture(a.shape)) and
                    np.array_equal(a[observed], field[observed])):
                raise ValueError("The target disk or an observed value changed")
            before.update(src.read_bytes())
            for sub, values in (("raw", field), ("observed", observed)):
                dst = output/sub/"FRONT"/name
                np.save(dst, values, allow_pickle=False)
                after.update(dst.read_bytes())
            counts.append(int(observed.sum()))
        summary[phase] = dict(maps=len(counts), originally_complete=counts.count(int(CIRCLE.sum())),
                              observed_cells=sum(counts), filled_cells=int(CIRCLE.sum()) * len(counts) - sum(counts))
    result = dict(version=VERSION, cells_per_map=int(CIRCLE.sum()), step_mm=.1, diameter_mm=9.,
                  sigma_mm=SIGMA / 10, partitions=summary, source_sha256=before.hexdigest(),
                  output_sha256=after.hexdigest(), split_sha256=sha256(split_file.read_bytes()).hexdigest())
    (output/"preprocessing.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("source", "output", "split-file"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    info = build_dataset(args.source, args.output, args.split_file)
    print(info["version"], info["cells_per_map"], "cells per map")
