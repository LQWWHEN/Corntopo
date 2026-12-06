"""Two-time transport of physical image/SIA states around a shared Fourier center."""

import math
from typing import NamedTuple

from neuralop.models import FNO
import torch
from torch import nn
from torch.nn import functional as F

from model.fm_common import masked_mse
from model.fm_sia import JointFlowMatching
from model.no import OperatorModule
from model.symmetric_residual_flow import (
    RESIDUAL_FEATURES, STATE_POOL, FourierCenter, SymmetricResidualFlow,
)


BASE_STEP = 1 / 16
ENDPOINT_STEPS = (1, 2, 4, 8, 16)


class ShortcutCondition(NamedTuple):
    reference: torch.Tensor
    center_image: torch.Tensor
    image_center_D: torch.Tensor
    center_q: torch.Tensor
    pre_mask: torch.Tensor
    spatial: torch.Tensor
    clinical: torch.Tensor

    def select(self, rows):
        return ShortcutCondition(*(value[rows] for value in self))


class JointCorrection(OperatorModule):
    """A full-grid image correction and a coupled two-component SIA correction."""

    def __init__(self, clinical_width):
        super().__init__()
        self.project = nn.Conv2d(64, RESIDUAL_FEATURES, 1)
        context_dim = clinical_width + 2 + 2 + 3
        self.film = nn.Linear(context_dim, 2 * RESIDUAL_FEATURES)
        self.image = FNO(n_modes=(16, 16), in_channels=3 + RESIDUAL_FEATURES, out_channels=1,
                         hidden_channels=32, n_layers=3, domain_padding=.05, domain_padding_mode='symmetric')
        self.sia = nn.Sequential(nn.Linear(context_dim + STATE_POOL**2, 64), nn.GELU(),
                                 nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 2))

    def forward(self, image, q, time, span, condition):
        end = time + span
        # Retain the direction of approach to the origin while the velocity stays continuous there.
        span_fraction = span / end.clamp_min(torch.finfo(end.dtype).tiny)
        time_features = torch.stack((time, span, span_fraction), dim=1)
        context = torch.cat((condition.clinical, condition.center_q, q, time_features), dim=1)
        gain, shift = self.film(context)[:, :, None, None].chunk(2, dim=1)
        spatial = condition.spatial * (1 + gain) + shift
        known = condition.pre_mask.to(image)
        image_input = torch.cat((image, condition.center_image, known, spatial), dim=1)
        image_correction = self.image(image_input)
        grid = (STATE_POOL, STATE_POOL)
        pooled = F.adaptive_avg_pool2d(image, grid) / F.adaptive_avg_pool2d(known, grid).clamp_min(1e-8)
        q_correction = self.sia(torch.cat((context, pooled.flatten(1)), dim=1))
        return image_correction, q_correction


class ShortcutFieldFlow(JointFlowMatching):
    """Joint single-evaluation endpoints anchored to an explicitly fitted physical mean."""

    uses_preoperative_mask = True
    uses_shortcut_field_flow = True

    # Keep 071's physical source, per-label randomness, and native preoperative input contract.
    validate_condition = staticmethod(SymmetricResidualFlow.validate_condition)
    smooth_source = staticmethod(SymmetricResidualFlow.smooth_source)
    evaluation_source = SymmetricResidualFlow.evaluation_source

    def __init__(self, args, stats):
        super().__init__(None, None, stats['sia']['mean'], stats['sia']['std'], sample_steps=args.sample_steps,
                         method=args.ode_solver, lambda_sia=args.lambda_sia)
        self.image_scale = float(stats['image']['scale'])
        mean_change = torch.as_tensor(stats['image']['mean_change'], dtype=torch.float32)
        if (args.image_size != 128 or len(args.conditions) != 4 or args.ode_solver != 'euler'
                or getattr(args, 'sia_mode', 'vector') != 'vector' or getattr(args, 'sia_ref', 1.) != 1.):
            raise ValueError('Shortcut field flow requires native FRONT, four clinical fields and physical vector Euler evaluation')
        if (not math.isfinite(self.image_scale) or self.image_scale <= 0 or mean_change.shape != (128, 128)
                or not torch.isfinite(mean_change).all()):
            raise ValueError('Expected a finite normalized fold reference and positive physical image scale')
        self.center = FourierCenter(args, mean_change)
        self.correction = JointCorrection(args.clinical_embed_dim)

    def _condition(self, pre, center):
        reference = torch.where(center.pre_mask, pre + self.center.mean_change, 0.)
        return ShortcutCondition(reference, center.center_image, (center.center_image - reference) * self.image_scale,
                                 center.center_q, center.pre_mask, self.correction.project(center.spatial), center.clinical)

    def velocity(self, image, q, time, span, condition):
        image = torch.where(condition.pre_mask, image, 0.)
        image_delta, q_delta = self.correction(image, q, time, span, condition)
        end = time + span
        image_velocity = condition.image_center_D - image + end[:, None, None, None] * image_delta
        q_velocity = condition.center_q - q + end[:, None] * q_delta
        return torch.where(condition.pre_mask, image_velocity, 0.), q_velocity

    @staticmethod
    def _training_schedule(pre, time):
        batch = len(pre)
        on_shortcut = torch.rand(batch, device=pre.device) < .25
        local_time = torch.rand(batch, device=pre.device, dtype=pre.dtype) if time is None else time.to(pre)
        if local_time.shape != (batch,) or not torch.isfinite(local_time).all() or (
                (local_time < 0) | (local_time >= 1)).any():
            raise ValueError('Expected one finite instantaneous training time in [0,1) per eye')
        levels = torch.randint(4, (batch,), device=pre.device)
        possible_spans = pre.new_tensor((1 / 8, 1 / 4, 1 / 2, 1.))
        lengths = possible_spans[levels]
        position = torch.floor(torch.rand_like(local_time) / lengths) * lengths
        return torch.where(on_shortcut, position, local_time), torch.where(on_shortcut, lengths, 0.)

    @torch.no_grad()
    def _sources(self, pre, target_q, noise):
        if noise is None:
            return self.smooth_source(torch.randn_like(pre), torch.randn_like(pre)), torch.randn_like(target_q)
        if not isinstance(noise, (tuple, list)) or len(noise) != 2 or noise[0].shape != pre.shape or noise[1].shape != target_q.shape:
            raise ValueError('Explicit sources must match the image and SIA shapes')
        return tuple(source.to(pre) for source in noise)

    @staticmethod
    def _bridge(pre_mask, common, image_target, target_q, image_noise, q_noise, time):
        image_source = torch.where(pre_mask, image_noise, 0.)
        image, image_velocity = SymmetricResidualFlow.training_path(image_target, image_source, time, common)
        q, q_velocity = SymmetricResidualFlow.training_path(target_q, q_noise, time, None)
        return image, q, image_velocity, q_velocity

    @torch.no_grad()
    def shortcut_target(self, image, q, time, span, condition):
        """Average two consecutive half-step speeds, detaching the complete teacher."""
        half = span / 2
        teacher_span = torch.where(half == BASE_STEP, 0., half)
        first_image, first_q = self.velocity(image, q, time, teacher_span, condition)
        mid_image = torch.where(condition.pre_mask, image + half[:, None, None, None] * first_image, 0.)
        mid_q = q + half[:, None] * first_q
        second_image, second_q = self.velocity(mid_image, mid_q, time + half, teacher_span, condition)
        return (first_image + second_image) / 2, (first_q + second_q) / 2

    def forward(self, pre, post, sia_vector=None, clinical=None, mask=None, t=None, noise=None,
                sia_magnitude=None, pre_mask=None):
        self.validate_condition(pre, clinical, pre_mask)
        if (post.shape != pre.shape or mask is None or mask.shape != pre.shape or sia_vector is None
                or sia_vector.shape != (len(pre), 2) or not torch.isfinite(sia_vector).all()):
            raise ValueError('Expected paired images, a common mask and finite physical SIA vectors')
        center = self.center(pre, clinical, pre_mask)
        condition = self._condition(pre, center)
        common = mask.bool() & center.pre_mask
        target_q = sia_vector.to(pre)
        center_error = torch.where(common, center.center_image - post, 0.) * self.image_scale
        center_image_loss = masked_mse(center_error, torch.zeros_like(center_error), common)
        center_q_loss = F.mse_loss(center.center_q, target_q)

        with torch.no_grad():
            time, span = self._training_schedule(pre, t)
            image_target = (post - condition.reference) * self.image_scale
            image_noise, q_noise = self._sources(pre, target_q, noise)
            image, q, image_velocity, q_velocity = self._bridge(center.pre_mask, common, image_target, target_q,
                                                                image_noise, q_noise, time)
            rows = (span > 0).nonzero(as_tuple=True)[0]
            if len(rows):
                image_velocity[rows], q_velocity[rows] = self.shortcut_target(
                    image[rows], q[rows], time[rows], span[rows], condition.select(rows))
        prediction, q_prediction = self.velocity(image, q, time, span, condition)
        # A single batch mean gives each supervision mode its realized share of eyes.
        flow_image_loss = masked_mse(prediction, image_velocity, common)
        flow_q_loss = F.mse_loss(q_prediction, q_velocity)
        image_loss, vector_loss = center_image_loss + flow_image_loss, center_q_loss + flow_q_loss
        return dict(loss=image_loss + self.lambda_sia * vector_loss, loss_image=image_loss, loss_sia=vector_loss,
                    loss_center_image=center_image_loss, loss_center_vector=center_q_loss,
                    loss_flow_image=flow_image_loss, loss_flow_vector=flow_q_loss)

    @torch.no_grad()
    def sample(self, pre, clinical=None, noise=None, steps=None, method=None, pre_mask=None):
        self.validate_condition(pre, clinical, pre_mask)
        center = self.center(pre, clinical, pre_mask)
        return dict(pred=center.center_image, sia_vector=center.center_q, sia=center.center_q.norm(dim=-1))

    @torch.no_grad()
    def prepare_flow_condition(self, pre, clinical, pre_mask):
        self.validate_condition(pre, clinical, pre_mask)
        return self._condition(pre, self.center(pre, clinical, pre_mask))

    def distribution_source(self, labels, seed, index, pre):
        return SymmetricResidualFlow.distribution_source(self, labels, seed, index, pre)

    @torch.no_grad()
    def sample_endpoint_from_condition(self, condition, image_noise, q_noise, steps=1):
        if steps not in ENDPOINT_STEPS:
            raise ValueError('Expected 1, 2, 4, 8 or 16 dyadic steps')
        if image_noise.shape != condition.center_image.shape or q_noise.shape != condition.center_q.shape:
            raise ValueError('Residual sources do not match the conditioned image and vector shapes')
        image = torch.where(condition.pre_mask, image_noise.to(condition.center_image), 0.)
        q = q_noise.to(condition.center_q)
        width = 1 / steps
        span = q.new_full((len(q),), 0. if width == BASE_STEP else width)
        for index in range(steps):
            time = q.new_full((len(q),), index * width)
            image_velocity, q_velocity = self.velocity(image, q, time, span, condition)
            image, q = image + width * image_velocity, q + width * q_velocity
        prediction = torch.where(condition.pre_mask, condition.reference + image / self.image_scale, 0.)
        return dict(pred=prediction, sia_vector=q, sia=q.norm(dim=-1))
