"""Focused checks for the preprocessing contract. No model fitting."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pentacam import SIGMA, aperture, build_dataset, complete_power


def test_coordinates_and_observed_cells():
    r, c = np.indices((141, 141))
    a = (43 + r/100. - c/200.).astype(np.float32)
    disk = (r - 70)**2 + (c - 70)**2 <= 2025
    a[:33] = np.nan
    field, observed = complete_power(a)
    assert disk.sum() == 6361
    assert np.array_equal(np.isfinite(field), disk)
    assert np.array_equal(observed, disk & np.isfinite(a))
    assert np.array_equal(field[observed], a[observed])
    assert np.array_equal(complete_power(field)[0], field, equal_nan=True)
    cropped, seen = complete_power(a[6:134, 6:134])
    np.testing.assert_array_equal(cropped, field[6:134, 6:134])
    np.testing.assert_array_equal(seen, observed[6:134, 6:134])
    assert np.isfinite(cropped[19, 64]) and not np.isfinite(cropped[18, 64])


def test_gaussian_only_uses_original_inner_support():
    rng = np.random.default_rng(17)
    a = rng.normal(43, 1.5, (128, 128))
    a[:44] = np.nan
    a[65:69, 56:66] = np.nan
    field, known = complete_power(a)
    a[~aperture(a.shape)] = 900
    np.testing.assert_array_equal(field, complete_power(a)[0])
    for site in [(19, 64), (37, 68), (66, 61)]:
        d2 = np.sum((np.argwhere(known) - site)**2, axis=1)
        weights = np.exp(-(d2 - d2.min()) / (2 * SIGMA**2))
        np.testing.assert_allclose(field[site], np.average(a[known], weights=weights), atol=1e-10, rtol=0)
    sparse = np.full_like(a, np.nan)
    sparse[109, 64] = 43.
    np.testing.assert_allclose(complete_power(sparse)[0][aperture(a.shape)], 43.)


def test_per_eye_and_visit_independence(tmp_path):
    source = tmp_path / "source"
    inputs = source / "raw" / "FRONT"
    inputs.mkdir(parents=True)
    split = tmp_path / "folds.json"
    split.write_text(json.dumps({"folds":[{"train":[1],"val":[2],"test":[3]}]}))
    for i in range(1, 4):
        for offset, phase in enumerate(("pre", "post")):
            a = np.full((141,141), 39. + i + offset)
            a[:36] = np.nan
            np.save(inputs/f"{i}_{phase}.npy", a)
    first, second = tmp_path/"one", tmp_path/"two"
    info = build_dataset(source, first, split)
    assert info["partitions"]["pre"]["maps"] == 3
    p = inputs/"1_post.npy"
    np.save(p, np.load(p) + 12)
    build_dataset(source, second, split)
    for path in (first/"raw"/"FRONT").glob("*.npy"):
        a, b = np.load(path), np.load(second/path.relative_to(first))
        np.testing.assert_allclose(b - a, np.where(aperture(a.shape), 12. if path.name == p.name else 0., np.nan))
    assert not np.load(first/"observed"/"FRONT"/"1_pre.npy")[26,70]
    assert np.isfinite(np.load(first/"raw"/"FRONT"/"1_pre.npy")[26,70])


if __name__ == "__main__":
    from tempfile import TemporaryDirectory
    test_coordinates_and_observed_cells()
    test_gaussian_only_uses_original_inner_support()
    with TemporaryDirectory() as tmp:
        test_per_eye_and_visit_independence(Path(tmp))
    print("PASS coordinates, Gaussian reconstruction, visit isolation")
