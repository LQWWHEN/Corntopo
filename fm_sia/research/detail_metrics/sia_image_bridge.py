"""Fit a small masked conditional surface from clinical SIA to power-map residuals."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import linear_sum_assignment


NODES_D = (-0.75, 0.0, 0.75)
WIDTH_D = 0.60
RIDGE = 0.05
MIN_PATIENTS = 16
FEATURE_CENTERS_D = np.asarray(tuple(product(NODES_D, repeat=2)))


def sia_features(q):
    """Nine fixed Gaussian features of physical, native double-angle vectors in D."""
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 2 or not np.isfinite(q).all():
        raise ValueError('Expected finite physical SIA vectors with shape [eyes, 2]')
    delta = q[:, None, :] - FEATURE_CENTERS_D
    return np.exp(-np.square(delta).sum(axis=-1) / (2 * WIDTH_D**2))


@dataclass(frozen=True)
class Surface:
    feature_center: np.ndarray
    coefficients: np.ndarray
    patient_support: np.ndarray

    def predict(self, q, pre_valid):
        """Return physical D corrections on the supplied preoperative domain."""
        features = sia_features(q)
        pre_valid = np.asarray(pre_valid, dtype=bool)
        if pre_valid.shape != (len(features), *self.patient_support.shape):
            raise ValueError('The preoperative mask must match the requested eyes and training grid')
        correction = features @ self.coefficients.reshape(-1, features.shape[1]).T
        center = np.einsum('hwk,hwk->hw', self.feature_center, self.coefficients)
        correction = correction.reshape(pre_valid.shape) - center
        return np.where(pre_valid & (self.patient_support >= MIN_PATIENTS), correction, 0.0)


def fit_surface(q, residual, observed, patients):
    """Learn a ridge spatial surface on training patients with observed pixel-wise weights."""
    features = sia_features(q)
    residual = np.asarray(residual, dtype=np.float64)
    observed = np.asarray(observed, dtype=bool)
    patients = np.asarray(patients)
    if (residual.ndim != 3 or residual.shape != observed.shape or not len(features)
            or len(residual) != len(features) or patients.shape != (len(features),)
            or not np.isfinite(residual[observed]).all()):
        raise ValueError('Expected matched training vectors, residuals, observations and patient labels')

    valid = observed.reshape(len(features), -1)
    _, groups = np.unique(patients, return_inverse=True)
    weight = np.zeros(valid.shape, dtype=np.float64)
    support = np.zeros(valid.shape[1], dtype=np.int32)
    for patient in range(groups.max() + 1):
        rows = np.flatnonzero(groups == patient)
        count = valid[rows].sum(axis=0)
        support += count > 0
        weight[rows] = valid[rows] / np.maximum(count, 1)

    _, height, width = residual.shape
    count = features.shape[1]
    active = support >= MIN_PATIENTS
    center = np.zeros((len(support), count), dtype=np.float64)
    coefficients = np.zeros_like(center)
    if active.any():
        weight = weight[:, active] / support[active]
        feature_products = (features[:, :, None] * features[:, None, :]).reshape(len(features), -1)
        mean_features = weight.T @ features
        gram = (weight.T @ feature_products).reshape(-1, count, count)
        gram -= mean_features[:, :, None] * mean_features[:, None, :]
        gram += RIDGE * np.eye(count)
        response = weight * np.where(observed, residual, 0.0).reshape(len(features), -1)[:, active]
        rhs = response.T @ features - response.sum(axis=0)[:, None] * mean_features
        center[active] = mean_features
        coefficients[active] = np.linalg.solve(gram, rhs[..., None])[..., 0]
    return Surface(center.reshape(height, width, count), coefficients.reshape(height, width, count),
                   support.reshape(height, width))


def same_eye_patient_mismatch(eye, patient, seed):
    """Assign each eye one same-side donor, without using its patient or outcome."""
    eye, patient = np.asarray(eye), np.asarray(patient)
    if eye.ndim != 1 or patient.shape != eye.shape or not len(eye) or not np.isin(eye, ('OD', 'OS')).all():
        raise ValueError('Expected one valid native eye side and patient label per case')
    rng = np.random.default_rng(seed)
    donor = np.empty(len(eye), dtype=int)
    for side in np.unique(eye):
        rows = np.flatnonzero(eye == side)
        cost = rng.random((len(rows), len(rows)))
        group = patient[rows]
        cost[group[:, None] == group] = np.inf
        recipients, senders = linear_sum_assignment(cost)
        donor[rows[recipients]] = rows[senders]
    return donor
