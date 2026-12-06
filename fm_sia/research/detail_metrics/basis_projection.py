"""Orthogonal image-residual error terms on a caller-supplied common pixel domain."""

import numpy as np


def _sse(values):
    return float(values @ values)


def project_masked_basis(target, prediction, columns, *, atol_D2=1e-10, rtol=1e-10):
    """Project physical residual vectors onto the restricted columns using float64 SVD.

    Rows of ``columns`` must correspond to the shared valid pixels in both input vectors.
    The result includes a signed cross term to preserve the archived prediction's total SSE.
    """
    target, prediction, columns = (np.asarray(x, dtype=np.float64) for x in (target, prediction, columns))
    if (target.ndim != 1 or prediction.shape != target.shape or columns.ndim != 2
            or columns.shape[0] != len(target) or not columns.size):
        raise ValueError('Expected two residual vectors and nonempty aligned basis columns')
    if not all(np.isfinite(x).all() for x in (target, prediction, columns)):
        raise ValueError('Physical residuals and basis must be finite on the scoring domain')
    u, singular, _ = np.linalg.svd(columns, full_matrices=False)
    keep = singular > singular[0] * (max(columns.shape) * np.finfo(np.float64).eps)
    rank = int(keep.sum())
    u = u[:, keep]
    projected_target, projected_prediction = u.T @ target, u.T @ prediction
    outside_target = target - u @ projected_target
    outside_prediction = prediction - u @ projected_prediction
    energies = dict(true_residual=_sse(target), represented_residual=_sse(projected_target),
                    actual=_sse(target - prediction), truncation=_sse(outside_target),
                    within_basis=_sse(projected_target - projected_prediction), off_basis=_sse(outside_prediction),
                    cross=-2 * float(outside_target @ outside_prediction))
    error = energies['actual'] - sum(energies[k] for k in ('truncation', 'within_basis', 'off_basis', 'cross'))
    reference_error = energies['true_residual'] - energies['represented_residual'] - energies['truncation']
    bound = atol_D2 + rtol * max(energies['actual'], energies['true_residual'], _sse(prediction))
    if max(abs(error), abs(reference_error)) > bound:
        raise ArithmeticError('Projection energy identity failed')
    smallest = float(singular[rank - 1]) if rank else None
    condition = float(singular[0] / smallest) if rank else None
    return dict(energies_D2=energies, pixels=len(target), rank=rank, smallest_retained_singular=smallest,
                condition=condition, closure_D2=error, reference_closure_D2=reference_error)
