"""Same-target comparison for frozen numerical-map predictions.

The caller supplies patient groups only to pair and resample the records. No
per-patient table is included in the returned summary. Inputs use original D.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import binary_erosion
from skimage.metrics import structural_similarity

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "preprocessing"))
from pentacam import aperture, complete_power


DISK = aperture((128, 128))
REGIONS = ("full_disk", "original_pair", "observed_post", "filled_post", "any_fill")
IMAGE = ("PSNR", "SSIM", "RMSE", "MAE", "RMSE_raw", "MAE_raw")
STABLE = "Axis_ge_0p1D_MAE_deg"
NONZERO = "Axis_nonzero_MAE_deg"
CLINICAL = ("SIA_MAE", "SIA_RMSE", "Vector_RMSE", STABLE, NONZERO)
BASELINES = ("P", "PM")


def regions(original_pre, original_post):
    if not (original_pre.shape == original_post.shape and original_pre.shape[1:] == DISK.shape):
        raise ValueError("Expected matched source masks on the 128 crop")
    paired = original_pre & original_post
    return dict(zip(REGIONS, (np.broadcast_to(DISK, paired.shape), DISK & paired, DISK & original_post,
                              DISK & ~original_post, DISK & ~paired), strict=True))


def clinical_values(q, q_ref, magnitude):
    """Per-eye sufficient statistics. Treat direction as a 180-degree periodic axis."""
    q, q_ref, magnitude = [np.asarray(x, np.float64) for x in (q, q_ref, magnitude)]
    if (q.shape != q_ref.shape or q.shape != (len(magnitude), 2) or magnitude.shape != (len(q),)
            or not all(np.isfinite(a).all() for a in (q, q_ref, magnitude)) or np.any(magnitude < 0)):
        raise ValueError("Invalid physical SIA predictions")
    strength = np.linalg.norm(q_ref, axis=1)
    ds = magnitude-strength
    v2 = ((q-q_ref)**2).sum(1)
    dot = (q*q_ref).sum(1)
    det = q[:, 0]*q_ref[:, 1]-q[:, 1]*q_ref[:, 0]
    angle = np.degrees(np.arctan2(abs(det), dot)) * .5
    angle[np.linalg.norm(q, axis=1) <= 1e-8] = 90.
    stable, nonzero = strength >= .1, strength > 1e-8
    return np.column_stack((np.ones_like(ds), abs(ds), ds**2, v2, stable, stable*angle, nonzero, nonzero*angle))


def image_values(pred, target, zones, minimum, scale):
    """Compute one SSIM map per eye, restricting its 7x7 centers per region."""
    for a in (pred, target):
        if not np.all(np.isfinite(a) == DISK[None]):
            raise ValueError("Each image must contain exactly the fixed disk")
    normalize = lambda a: np.where(DISK, (a.astype(np.float32)-minimum)/scale, 0.).astype(np.float32)
    p, y = normalize(pred), normalize(target)
    smap = np.stack([structural_similarity(t, x, data_range=1., win_size=7, full=True)[1]
                     for t, x in zip(y, p, strict=True)]).astype(float)
    diff = np.where(DISK, pred.astype(float)-target.astype(float), 0.)
    result = {}
    for key, mask in zones.items():
        centers = binary_erosion(mask, structure=np.ones((1, 7, 7)), border_value=0)
        reduce = lambda x: x.sum((1, 2))
        result[key] = np.column_stack((reduce(mask), reduce(abs(diff)*mask), reduce(diff**2*mask),
                                       reduce(smap*centers)/np.maximum(reduce(centers), 1),
                                       centers.any((1, 2))))
    return result


def ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 0)


def fold_image(total, scale):
    pixels, absolute, squared, similarity, n = np.moveaxis(total, -1, 0)
    mae = ratio(absolute, pixels)
    mse = ratio(squared, pixels)
    rmse = np.sqrt(mse)
    return dict(PSNR=-10*np.log10(np.maximum(mse/scale**2, 1e-12)), SSIM=ratio(similarity, n),
                MAE=mae/scale, RMSE=rmse/scale, MAE_raw=mae, RMSE_raw=rmse)


def fold_clinical(total):
    n, absolute, square, v2, stable, stable_error, nonzero, error = np.moveaxis(total, -1, 0)
    return {"SIA_MAE":ratio(absolute,n), "SIA_RMSE":np.sqrt(ratio(square,n)),
            "Vector_RMSE":np.sqrt(ratio(v2,n)), STABLE:ratio(stable_error,stable), NONZERO:ratio(error,nonzero)}


def number(x):
    return float(x) if np.isfinite(x) else None


def summary(x):
    return {"folds":[number(z) for z in x], "mean":number(np.mean(x)), "sd":number(np.std(x))}


def patient_draws(groups, reps=5000, seed=1218):
    """Use the same multiplicity in all folds and in both eyes of a person."""
    unique = sorted(set().union(*(set(part) for part in groups)))
    lookup = {p:i for i,p in enumerate(unique)}
    n = len(unique)
    samples = np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), size=reps)
    return [samples[:, [lookup[p] for p in f]].astype(float) for f in groups]


def evidence(folds, pairs, reps=5000, seed=1218):
    """Each fold includes groups, scale, and per-method per-eye sufficient statistics."""
    groups = [f["groups"] for f in folds]
    if len(folds)!=3 or not all(len(g) for g in groups):
        raise ValueError("Require three nonempty partitions")
    resamples = patient_draws(groups, reps, seed)
    methods = list(folds[0]["arms"])
    result = {"eyes":sum(map(len, groups)), "patients":len(set().union(*map(set,groups))),
              "fold_eyes":list(map(len,groups)), "scores":{}, "difference":{}, "counts":{},
              "bootstrap":{"reps":reps,"seed":seed,"cluster":"patient"}}
    for area in (*REGIONS, "clinical"):
        region, values, draws = {}, {}, {}
        counts = []
        for i, fold in enumerate(folds):
            z = fold["arms"][methods[0]][area]
            if area=="clinical":
                counts.append(dict(stable=int(z[:,4].sum()), nonzero=int(z[:,6].sum())))
            else:
                counts.append(dict(pixels=int(z[:,0].sum()), eyes=int((z[:,0]>0).sum()),
                                   ssim_eyes=int(z[:,4].sum())))
        result["counts"][area]=counts
        for name in methods:
            observed, iterations = [], []
            for f, w in zip(folds, resamples, strict=True):
                rows = f["arms"][name][area]
                if rows.shape[0] != w.shape[1]:
                    raise ValueError("Unpaired cases")
                decoder = fold_clinical if area=="clinical" else lambda x: fold_image(x,f["scale"])
                observed.append(decoder(rows.sum(0)))
                iterations.append(decoder(w @ rows))
            vals = {k:np.array([f[k] for f in observed]) for k in observed[0]}
            values[name] = vals
            draws[name] = {k:np.mean([f[k] for f in iterations], axis=0) for k in vals}
            region[name] = {k:summary(v) for k,v in vals.items()}
        result["scores"][area] = region
        result["difference"][area] = {}
        for new, old in pairs:
            change = {}
            for k in values[new]:
                delta = values[new][k] - values[old][k]
                b = draws[new][k] - draws[old][k]
                b = b[np.isfinite(b)]
                # Suppress intervals when many resamples lack eligible eyes.
                interval = np.quantile(b, [.025, .975]).tolist() if (
                    len(b) >= .95*reps and np.isfinite(delta).all()) else None
                change[k] = {**summary(delta), "ci95":interval,"usable_draws":len(b)}
            result["difference"][area][new+"__"+old] = change
    return result


def freeze_domain(native, support):
    """Map historical forecasts to the same radius using their own finite support."""
    if not np.array_equal(np.isfinite(native) & DISK, support & DISK):
        raise ValueError("Frozen forecast must follow preoperative support")
    return np.stack([complete_power(field)[0] for field in native])
