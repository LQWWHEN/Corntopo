"""Prepare one FRONT power map for the same routine used in paired training."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

if __package__:
    from .pentacam import VERSION, complete_power
else:
    from pentacam import VERSION, complete_power


def prepare_one(source, output):
    field, observed = complete_power(np.load(source, allow_pickle=False))
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=False)
    np.save(folder / "front.npy", field, allow_pickle=False)
    np.save(folder / "observed.npy", observed, allow_pickle=False)
    return int(np.isfinite(field).sum()), int(observed.sum())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="One raw FRONT .npy in diopters")
    parser.add_argument("--output", required=True, type=Path, help="New folder for front.npy and observed.npy")
    args = parser.parse_args()
    cells, observed = prepare_one(args.source, args.output)
    print(VERSION, cells, "cells,", observed, "observed,", cells - observed, "estimated")
