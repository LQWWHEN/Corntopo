"""A physical SIA mixture and its analytically marginalized image response."""

import math
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from model.encoder import ConditionEncoder
from model.fm_sia import JointFlowMatching
from model.symmetric_residual_flow import CenterOperator, SymmetricResidualFlow, native_axial_moments
from model.unet import ClinicalConditionEncoder


COMPONENTS = 3
RBF_CENTERS_D = tuple((x, y) for x in (-.75, 0., .75) for y in (-.75, 0., .75))
RBF_BANDWIDTH_D = .60
CHOLESKY_DIAGONAL_OFFSET_D = .03
DIRECTION_EPS_D = 1e-8
IMAGE_POINT_RULE = 'analytic expectation of the physical SIA-conditioned RBF image response'
SIA_POINT_RULE = 'expected physical radius by 32-node Gauss-Legendre with mixture mean direction and component fallback'


class Mixture(NamedTuple):
    logits: torch.Tensor
    mean: torch.Tensor
    scale_tril: torch.Tensor


class ImageResponse(NamedTuple):
    reference: torch.Tensor
    base_D: torch.Tensor
    coefficients_D: torch.Tensor
    known: torch.Tensor


def rbf_features(q_D):
    """Nine Gaussian features in the fixed native physical double-angle coordinates."""
    differences = q_D.unsqueeze(-2) - q_D.new_tensor(RBF_CENTERS_D)
    return torch.exp(-.5 * differences.square().sum(-1) / RBF_BANDWIDTH_D**2)


def fit_sia_rbf_mean(dataframe, training_labels, columns):
    training = dataframe.loc[dataframe.label_index.isin(training_labels), columns]
    q_D = torch.as_tensor(training.to_numpy(dtype=np.float64), dtype=torch.float64)
    if (not len(training_labels) or q_D.shape != (len(training_labels), 2) or not torch.isfinite(q_D).all()):
        raise ValueError('Expected one finite physical SIA vector per outer training eye')
    return rbf_features(q_D).mean(0).tolist()


def mixture_log_prob(q_D, logits, mean_D, scale_tril_D):
    """Log density of a physical 2D Gaussian mixture evaluated at one q per eye."""
    delta = (q_D[:, None] - mean_D).unsqueeze(-1)
    standardized = torch.linalg.solve_triangular(scale_tril_D, delta, upper=False)
    log_volume = scale_tril_D.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    component = -.5 * standardized.square().sum((-2, -1)) - log_volume - math.log(2 * math.pi)
    return torch.logsumexp(logits.log_softmax(-1) + component, dim=-1)


def mixture_rbf_expectation(logits, mean_D, scale_tril_D):
    """Analytic E[phi(q)] using each component's full covariance."""
    variance = RBF_BANDWIDTH_D**2
    covariance = scale_tril_D @ scale_tril_D.transpose(-2, -1)
    broadened = covariance + variance * torch.eye(2, device=mean_D.device, dtype=mean_D.dtype)
    factor = torch.linalg.cholesky(broadened)
    delta = (mean_D.unsqueeze(-2) - mean_D.new_tensor(RBF_CENTERS_D)).transpose(-2, -1)
    standardized = torch.linalg.solve_triangular(factor, delta, upper=False)
    log_det_half = factor.diagonal(dim1=-2, dim2=-1).log().sum(-1)
    log_expectation = math.log(variance) - log_det_half[..., None] - .5 * standardized.square().sum(-2)
    return (logits.softmax(-1)[..., None] * log_expectation.exp()).sum(dim=1)


def radius_quadrature():
    nodes, weights = np.polynomial.legendre.leggauss(32)
    return torch.from_numpy((nodes + 1) / 2), torch.from_numpy(weights / 2)


def gaussian_expected_radius(mean_D, scale_tril_D, points, weights):
    """Integrate the Laplace transform of a squared Gaussian norm in float64."""
    mean, factor = mean_D.double(), scale_tril_D.double()
    scale = (mean.square().sum(-1) + factor.square().sum((-2, -1))).sqrt()
    denominator = scale.clamp_min(torch.finfo(torch.float64).tiny)
    mean, factor = mean / denominator[..., None], factor / denominator[..., None, None]
    eigenvalues, eigenvectors = torch.linalg.eigh(factor @ factor.transpose(-2, -1))
    rotated_mean = (eigenvectors.transpose(-2, -1) @ mean.unsqueeze(-1)).squeeze(-1)
    u, weights = points.to(mean), weights.to(mean)
    t = (u / (1 - u)).square()
    scaled_variance = 2 * t[:, None] * eigenvalues.clamp_min(0).unsqueeze(-2)
    shifted_mean = rotated_mean.square().unsqueeze(-2) / (1 + scaled_variance)
    log_laplace = -.5 * torch.log1p(scaled_variance).sum(-1) - t * shifted_mean.sum(-1)
    integrand = -torch.expm1(log_laplace) / u.square()
    radius = scale * (integrand * weights).sum(-1) / math.sqrt(math.pi)
    return radius.to(mean_D.dtype)


class ClinicalMixtureEndpoint(JointFlowMatching):
    """p(q | pre) times a conditional image mean, marginalized before formal image scoring."""

    uses_preoperative_mask = True
    uses_clinical_mixture_endpoint = True

    def __init__(self, args, stats):
        super().__init__(None, None, stats['sia']['mean'], stats['sia']['std'],
                         sample_steps=args.sample_steps, method=args.ode_solver, lambda_sia=args.lambda_sia)
        self.image_scale = float(stats['image']['scale'])
        mean_change = torch.as_tensor(stats['image']['mean_change'], dtype=torch.float32)
        feature_mean = torch.as_tensor(stats['sia_rbf_mean'], dtype=torch.float32)
        if (mean_change.shape != (128, 128) or not torch.isfinite(mean_change).all()
                or not math.isfinite(self.image_scale) or self.image_scale <= 0):
            raise ValueError('Expected a finite normalized fold reference and positive physical image scale')
        if (feature_mean.shape != (len(RBF_CENTERS_D),)
                or not ((feature_mean >= 0) & (feature_mean <= 1)).all()):
            raise ValueError('Expected nine empirical outer-training RBF means')
        self.register_buffer('mean_change', mean_change, persistent=False)
        self.register_buffer('sia_rbf_mean', feature_mean, persistent=False)
        points, weights = radius_quadrature()
        self.register_buffer('radius_points', points, persistent=False)
        self.register_buffer('radius_weights', weights, persistent=False)
        self.encoder = ConditionEncoder()
        self.operator = CenterOperator(args, out_channels=1 + len(RBF_CENTERS_D))
        self.clinical = ClinicalConditionEncoder(len(args.conditions), args.clinical_embed_dim).global_encoder
        self.mixture_head = nn.Sequential(nn.Linear(3 * 512 + args.clinical_embed_dim, 128), nn.SiLU(),
                                          nn.Linear(128, COMPONENTS * 6))
        # Equal initial weights and variance, with separate means and zero global mean.
        # The offset bounds the Cholesky diagonals. A full covariance can still have a smaller eigenvalue.
        initial_scale = math.log(math.expm1(.35 - CHOLESKY_DIAGONAL_OFFSET_D))
        means = ((-.30, 0.), (.15, -.26), (.15, .26))
        bias = [(0., x, y, initial_scale, 0., initial_scale) for x, y in means]
        nn.init.zeros_(self.mixture_head[-1].weight)
        with torch.no_grad():
            self.mixture_head[-1].bias.copy_(self.mixture_head[-1].bias.new_tensor(bias).flatten())

    def evaluation_source(self, labels, seed, sample_index):
        return torch.zeros(len(labels), self.state_dim)

    def prepare(self, pre, clinical, pre_mask):
        SymmetricResidualFlow.validate_condition(pre, clinical, pre_mask)
        known = pre_mask.bool()
        pre = torch.where(known, pre, 0.)
        features = self.encoder(pre)
        embedded = self.clinical(clinical)
        reference = torch.where(known, pre + self.mean_change, 0.)
        maps, _ = self.operator(reference, features, embedded)
        base_D, coefficients_D = maps[:, :1], maps[:, 1:]
        vector_features = torch.cat((native_axial_moments(features[-1], known), embedded), dim=1)
        raw = self.mixture_head(vector_features).reshape(len(pre), COMPONENTS, 6)
        logits, mean_D = raw[..., 0], raw[..., 1:3]
        l11, l22 = (F.softplus(raw[..., i]) + CHOLESKY_DIAGONAL_OFFSET_D for i in (3, 5))
        l21 = raw[..., 4]
        scale_tril_D = torch.stack((l11, torch.zeros_like(l11), l21, l22), dim=-1)
        return (ImageResponse(reference, base_D, coefficients_D, known),
                Mixture(logits, mean_D, scale_tril_D.reshape(len(pre), COMPONENTS, 2, 2)))

    def response_image(self, response, moment):
        modulation = torch.einsum('bj,bjhw->bhw', moment - self.sia_rbf_mean, response.coefficients_D)
        prediction = response.reference + (response.base_D + modulation[:, None]) / self.image_scale
        return torch.where(response.known, prediction, 0.)

    def point_sia(self, mixture):
        weights = mixture.logits.softmax(-1)
        mean = (weights.unsqueeze(-1) * mixture.mean).sum(1)
        component_radius = gaussian_expected_radius(mixture.mean, mixture.scale_tril,
                                                    self.radius_points, self.radius_weights)
        radius = (weights * component_radius).sum(-1)
        fallback = mixture.mean.gather(1, weights.argmax(-1)[:, None, None].expand(-1, 1, 2)).squeeze(1)
        direction = torch.where(mean.norm(dim=-1, keepdim=True) > DIRECTION_EPS_D, mean, fallback)
        length = direction.norm(dim=-1, keepdim=True)
        q = torch.where(length > DIRECTION_EPS_D, direction * (radius[:, None] / length.clamp_min(DIRECTION_EPS_D)), 0.)
        return dict(sia_vector=q, sia=q.norm(dim=-1))

    @staticmethod
    def observed_q(q, pre):
        if q is None or q.shape != (len(pre), 2) or not torch.isfinite(q).all():
            raise ValueError('Expected a finite physical double-angle vector per eye')
        return q.to(pre)

    def forward(self, pre, post, sia_vector=None, clinical=None, mask=None, t=None, noise=None,
                sia_magnitude=None, pre_mask=None):
        if post.shape != pre.shape or mask is None or mask.shape != pre.shape:
            raise ValueError('Expected paired native images and their common validity mask')
        target = self.observed_q(sia_vector, pre)
        response, mixture = self.prepare(pre, clinical, pre_mask)
        common = mask.bool() & response.known
        oracle = self.response_image(response, rbf_features(target))
        marginal = self.response_image(response, mixture_rbf_expectation(*mixture))
        conditional_error = torch.where(common, oracle - post, 0.) * self.image_scale
        marginal_error = torch.where(common, marginal - post, 0.) * self.image_scale
        count = common.flatten(1).sum(1)
        # Average eyes with observed image pixels and retain all clinical labels.
        squared = torch.cat((conditional_error, marginal_error), dim=1).square().sum((-2, -1))
        conditional_loss, marginal_loss = (
            (squared / count.clamp_min(1)[:, None]).sum(0) / (count > 0).sum().clamp_min(1)
        ).unbind()
        image_loss = .5 * (conditional_loss + marginal_loss)
        sia_loss = -mixture_log_prob(target, *mixture).mean()
        return dict(loss=image_loss + self.lambda_sia * sia_loss, loss_image=image_loss, loss_sia=sia_loss,
                    loss_conditional_image=conditional_loss, loss_marginal_image=marginal_loss)

    @torch.no_grad()
    def sample(self, pre, clinical=None, noise=None, steps=None, method=None, pre_mask=None):
        response, mixture = self.prepare(pre, clinical, pre_mask)
        pred = self.response_image(response, mixture_rbf_expectation(*mixture))
        return dict(pred=pred, **self.point_sia(mixture))

    @torch.no_grad()
    def predict_conditioned(self, pre, clinical, pre_mask, observed_q):
        """Score three image responses from one preoperative pass for a frozen diagnostic."""
        q = self.observed_q(observed_q, pre)
        response, mixture = self.prepare(pre, clinical, pre_mask)
        marginal = self.response_image(response, mixture_rbf_expectation(*mixture))
        oracle = self.response_image(response, rbf_features(q))
        training = self.response_image(response, self.sia_rbf_mean.expand(len(pre), -1))
        return dict(pred=marginal, marginal=marginal, oracle=oracle, training_moment=training,
                    mixture_logits=mixture.logits, mixture_mean_D=mixture.mean, mixture_scale_tril_D=mixture.scale_tril,
                    **self.point_sia(mixture))
