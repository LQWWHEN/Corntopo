"""Paired patient resampling for prespecified, separately trained module controls."""
import numpy as np

DRAWS = 20000
SEED = 100303
METRICS = ('PSNR', 'SSIM', 'RMSE', 'MAE', 'residual_skill', 'highpass_rmse_D',
           'gradient_mae_D_per_pixel', 'adjusted_accuracy', 'SIA_MAE',
           'SIA_RMSE', 'Vector_RMSE', 'Axis_ge_0p1D_MAE_deg', 'Axis_nonzero_MAE_deg')


def pack_eye(image, detail, clinical):
    """Combine common-mask image errors, detail sums and clinical totals for one eye."""
    n, absolute, squared, ssim = image
    if n != detail['pixels'] or not n or ssim is None or len(clinical) != 15 or clinical[0] != 1:
        raise ValueError('Expected paired per-eye scores with an eligible SSIM window')
    # Same physical angle convention and coverage as patient_ridge_scores.eye_rows.
    return (n, absolute, squared, ssim, detail['error_ss'], detail['residual_target_ss'],
            detail['highpass_error_ss'], detail['gradient_error_abs'], detail['edges'],
            clinical[0], *clinical[6:13])


def transform(sums, accuracy):
    """Pool pixels and eyes within each fold before taking square roots and ratios."""
    (px, absolute, squared, similarity, raw, reference, hp, gradient, edges,
     n, radius_abs, radius_sq, vector_sq, nz, nz_error, stable, stable_error) = np.moveaxis(sums, -1, 0)
    if any(np.any(a <= 0) for a in (px, reference, edges, n, nz, stable)):
        raise ValueError('Empty support in patient draw')
    mse = squared / px
    return np.stack((-10. * np.log10(np.maximum(mse, 1e-12)), similarity / n, np.sqrt(mse),
                     absolute / px, 1 - raw / reference, np.sqrt(hp / px), gradient / edges,
                     accuracy, radius_abs / n, np.sqrt(radius_sq / n), np.sqrt(vector_sq / n),
                     stable_error / stable, nz_error / nz), axis=-1)


def _index(folds, names, index):
    indexed = []
    for subjects, observations, pairs, wins in folds:
        subjects = np.array([index[p] for p in subjects])
        pairs = np.array([(index[p], index[q]) for p,q in pairs], dtype=int)
        wins = np.asarray(wins, dtype=float)
        observations = np.asarray(observations, dtype=float)
        if (observations.shape != (len(subjects), len(names), 17) or not np.isfinite(observations).all()
                or pairs.shape != (len(wins), 2) or wins.shape != (len(pairs), len(names))
                or not np.isin(wins, (0., .5, 1.)).all() or np.any(pairs[:,0] == pairs[:,1])
                or not np.isin(pairs, subjects).all()):
            raise ValueError('Mismatched patient, model or eye-pair inputs')
        shared = observations[:, :, [0, 5, 8, 9, 13, 15]]
        if not np.array_equal(shared, np.broadcast_to(shared[:, :1], shared.shape)):
            raise ValueError('Different ground truth, masks or axis eligibility')
        totals = np.zeros((len(index),len(names),17))
        np.add.at(totals, subjects, observations)
        indexed.append((totals.reshape(len(index),-1), pairs, wins))
    return indexed


def _estimate(rows, counts):
    totals, pairs, wins = rows
    w = counts[:, pairs[:, 0]] * counts[:, pairs[:, 1]]
    denominator = w.sum(axis=1, keepdims=True)
    if (denominator == 0).any():
        raise ValueError('No cross-patient pair in a fold')
    return transform((counts @ totals).reshape(len(counts), -1, 17), (w @ wins) / denominator)


def summarize(folds, names, contrasts, *, draws=DRAWS):
    """Each contrast maps a control name to its parent name and locked primary outcome."""
    if len(folds) != 3 or len(set(names)) != len(names) or not contrasts:
        raise ValueError('Expected three folds and unique named arms')
    people = sorted({person for subjects, *_ in folds for person in subjects})
    n = len(people)
    rows = _index(folds, names, {p:i for i,p in enumerate(people)})
    a = [names.index(control) for control in contrasts]
    b = [names.index(parent) for parent, _ in contrasts.values()]
    if any(x == y for x,y in zip(a,b)):
        raise ValueError('A control cannot be its own parent')
    rng = np.random.default_rng(SEED)
    probs = np.full(n, 1/n)
    observed = np.stack([_estimate(row, np.ones((1,n)))[0] for row in rows])
    diffs = observed[:,a] - observed[:,b]
    samples = np.empty((draws, len(a), len(METRICS)))
    for start in range(0, draws, 256):
        batch = samples[start:start+256]
        counts = rng.multinomial(n, probs, len(batch)).astype(float)
        estimates = sum(_estimate(row,counts) for row in rows) / 3
        batch[:] = estimates[:,a] - estimates[:,b]
    if not np.isfinite(samples).all():
        raise ValueError('Nonfinite bootstrap estimate')
    tail = .025 / len(contrasts)
    low, high, wide_low, wide_high = np.quantile(samples, [.025, .975, tail, 1-tail], axis=0)
    effects = {}
    for i, (control,(parent,primary)) in enumerate(contrasts.items()):
        j = METRICS.index(primary)
        effects[control] = dict(parent=parent, primary=primary,
            primary_adjusted=[float(wide_low[i,j]),float(wide_high[i,j])],
            intervals={k:[float(low[i,t]),float(high[i,t])] for t,k in enumerate(METRICS)},
            difference={k:diffs[:,i,t].tolist() for t,k in enumerate(METRICS)})
    return dict(draws=draws, seed=SEED, patients=n, primary_count=len(contrasts), tail=tail,
                models={name:{k:observed[:,m,j].tolist() for j,k in enumerate(METRICS)}
                        for m,name in enumerate(names)}, effects=effects)
