"""A deterministic Fourier center and a conditionally symmetric joint residual flow."""

import math
from typing import NamedTuple

from neuralop.models import FNO
import torch
from torch import nn
from torch.nn import functional as F

from model.axial_sia import axial_weights
from model.conditional_fno import ConditionalFNO
from model.encoder import ConditionEncoder
from model.fm_common import masked_mse
from model.fm_sia import JointFlowMatching, fixed_sia_noise
from model.no import OperatorModule
from model.unet import ClinicalConditionEncoder, ClinicalFusion


DISTRIBUTION_STEPS = 16
RESIDUAL_FEATURES = 8
STATE_POOL = 8
WHITE_NOISE_FRACTION = .1


class ResidualCondition(NamedTuple):
    center_image: torch.Tensor
    center_q: torch.Tensor
    pre_mask: torch.Tensor
    spatial: torch.Tensor
    clinical: torch.Tensor


class CenterOperator(ConditionalFNO):
    """Reuse the 066 projections and Fourier core for a single static correction."""

    def __init__(self, args, out_channels=1):
        super().__init__(modes=args.fno_modes, hidden_channels=args.fno_hidden_channels,
                         n_layers=args.fno_layers, domain_padding=args.fno_domain_padding,
                         out_channels=out_channels)
        del self.time_emb, self.time_projection
        self.clinical_fusion = ClinicalFusion(64, args.clinical_embed_dim, 'film')

    def forward(self, reference, features, embedding):
        spatial = self.clinical_fusion(self.project_features(features), embedding, None)
        return self.velocity(torch.cat((reference, spatial), dim=1)), spatial


def native_axial_moments(deep, known):
    coverage = F.adaptive_avg_pool2d(known.to(deep), deep.shape[-2:])
    weights = axial_weights(deep)[None] * coverage
    weights = weights / weights.abs().sum((-2, -1), keepdim=True).clamp_min(1e-8)
    return torch.einsum('bchw,bkhw->bkc', deep, weights).flatten(1)


class FourierCenter(nn.Module):
    def __init__(self, args, mean_change):
        super().__init__()
        self.encoder = ConditionEncoder()
        self.operator = CenterOperator(args)
        self.clinical = ClinicalConditionEncoder(len(args.conditions), args.clinical_embed_dim).global_encoder
        self.sia = nn.Sequential(nn.Linear(3 * 512 + args.clinical_embed_dim, 128), nn.SiLU(), nn.Linear(128, 2))
        nn.init.zeros_(self.sia[-1].weight)
        nn.init.zeros_(self.sia[-1].bias)
        self.register_buffer('mean_change', mean_change, persistent=False)

    def forward(self, pre, clinical, pre_mask):
        known = pre_mask.bool()
        pre = torch.where(known, pre, 0.)
        features = self.encoder(pre)
        embedding = self.clinical(clinical)
        reference = torch.where(known, pre + self.mean_change, 0.)
        correction, spatial = self.operator(reference, features, embedding)
        center_image = torch.where(known, reference + correction, 0.)
        moments = native_axial_moments(features[-1], known)
        center_q = self.sia(torch.cat((moments, embedding), dim=1))
        return ResidualCondition(center_image, center_q, known, spatial, embedding)


class ResidualVelocity(OperatorModule):
    def __init__(self, clinical_width):
        super().__init__()
        self.project = nn.Conv2d(64, RESIDUAL_FEATURES, 1)
        context_width = clinical_width + 2 + 2 + 1
        self.film = nn.Linear(context_width, 2 * RESIDUAL_FEATURES)
        self.image = FNO(n_modes=(16, 16), in_channels=3 + RESIDUAL_FEATURES, out_channels=1,
                         hidden_channels=32, n_layers=3, domain_padding=.05, domain_padding_mode='symmetric')
        self.sia = nn.Sequential(nn.Linear(context_width + STATE_POOL**2, 64), nn.GELU(),
                                 nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 2))

    def prepare(self, center):
        return center._replace(spatial=self.project(center.spatial))

    def base_velocity(self, image, q, time, condition):
        context = torch.cat((condition.clinical, condition.center_q, q, time[:, None]), dim=1)
        gain, shift = self.film(context)[:, :, None, None].chunk(2, dim=1)
        spatial = condition.spatial * (1 + gain) + shift
        known = condition.pre_mask.to(image)
        image_input = torch.cat((image, condition.center_image, known, spatial), dim=1)
        image_speed = torch.where(condition.pre_mask, self.image(image_input), 0.)
        grid = (STATE_POOL, STATE_POOL)
        pooled = F.adaptive_avg_pool2d(image, grid) / F.adaptive_avg_pool2d(known, grid).clamp_min(1e-8)
        q_speed = self.sia(torch.cat((context, pooled.flatten(1)), dim=1))
        return image_speed, q_speed

    def forward(self, image, q, time, condition):
        positive = self.base_velocity(image, q, time, condition)
        negative = self.base_velocity(-image, -q, time, condition)
        return tuple(.5 * (a - b) for a, b in zip(positive, negative, strict=True))


class SymmetricResidualFlow(JointFlowMatching):
    """Train the center and the residual velocity on mutually exclusive patient roles."""

    uses_preoperative_mask = True
    uses_symmetric_residual_flow = True

    def __init__(self, args, stats):
        super().__init__(None, None, stats['sia']['mean'], stats['sia']['std'],
                         sample_steps=args.sample_steps, method=args.ode_solver, lambda_sia=args.lambda_sia)
        self.image_scale = float(stats['image']['scale'])
        mean_change = torch.as_tensor(stats['image']['mean_change'], dtype=torch.float32)
        if (args.image_size != 128 or len(args.conditions) != 4 or args.ode_solver != 'euler'
                or getattr(args, 'sia_mode', 'vector') != 'vector' or getattr(args, 'sia_ref', 1.) != 1.):
            raise ValueError('Symmetric residual flow requires 128×128 maps, four conditions, Euler and physical vectors')
        if (not math.isfinite(self.image_scale) or self.image_scale <= 0 or mean_change.shape != (128, 128)
                or not torch.isfinite(mean_change).all()):
            raise ValueError('Expected a finite normalized fold reference and a positive physical image scale')
        self.center = FourierCenter(args, mean_change)
        self.residual = ResidualVelocity(args.clinical_embed_dim)

    @staticmethod
    def validate_condition(pre, clinical, pre_mask):
        if pre.ndim != 4 or pre.shape[1:] != (1, 128, 128) or not len(pre):
            raise ValueError('Expected a nonempty batch of native 128×128 FRONT inputs')
        if pre_mask is None or pre_mask.shape != pre.shape or clinical is None or clinical.shape != (len(pre), 4):
            raise ValueError('Expected the preoperative mask and four clinical conditions for every eye')

    def evaluation_source(self, labels, seed, sample_index):
        return torch.zeros(len(labels), self.state_dim)

    @staticmethod
    def smooth_source(white, fine):
        padded = F.pad(white, (1, 1, 1, 1), mode='reflect')
        rows = (padded[..., :-2] + 2 * padded[..., 1:-1] + padded[..., 2:]) / 4
        smoothed = (rows[..., :-2, :] + 2 * rows[..., 1:-1, :] + rows[..., 2:, :]) / 4
        # The two-dimensional kernel has an interior white-noise variance of (6/16)^2.
        return (smoothed + WHITE_NOISE_FRACTION * fine) / math.sqrt((6 / 16)**2 + WHITE_NOISE_FRACTION**2)

    @torch.no_grad()
    def distribution_source(self, labels, seed, source_index, pre):
        if not len(pre) or len(labels) != len(pre):
            raise ValueError('Each preoperative image requires one stable source label')
        pixels = pre[0].numel()
        raw = fixed_sia_noise(labels, seed, source_index, 2 * pixels + 2).to(pre)
        white, fine, q = raw.split((pixels, pixels, 2), dim=1)
        return self.smooth_source(white.reshape_as(pre), fine.reshape_as(pre)), q

    @staticmethod
    def training_path(target, source, time, observed):
        # Missing target pixels follow the unmodified Gaussian source during interpolation.
        target = torch.where(observed, target, source) if observed is not None else target
        shape = (len(time),) + (1,) * (source.ndim - 1)
        return torch.lerp(source, target, time.reshape(shape)), target - source

    def residual_losses(self, pre, post, target, clinical, known, common, time, noise):
        time = time.detach()
        with torch.no_grad():
            center = self.center(pre, clinical, known)
            image_target = (post - center.center_image) * self.image_scale
            q_target = target - center.center_q
            if noise is None:
                image_source = self.smooth_source(torch.randn_like(pre), torch.randn_like(pre))
                q_source = torch.randn_like(target)
            else:
                image_source, q_source = noise
            # The same random sign symmetrizes both outcomes and their sources.
            sign = (2 * torch.randint(2, (len(pre), 1), device=pre.device) - 1).to(pre)
            image_sign = sign[:, :, None, None]
            image_source = torch.where(known, image_source * image_sign, 0.)
            image_state, image_speed = self.training_path(image_target * image_sign, image_source, time, common)
            q_state, q_speed = self.training_path(q_target * sign, q_source * sign, time, None)
        residual_condition = self.residual.prepare(center)
        image_pred, q_pred = self.residual(image_state, q_state, time, residual_condition)
        return masked_mse(image_pred, image_speed, common), F.mse_loss(q_pred, q_speed)

    def forward(self, pre, post, sia_vector=None, clinical=None, mask=None, t=None, noise=None,
                sia_magnitude=None, pre_mask=None, center_role=None):
        self.validate_condition(pre, clinical, pre_mask)
        if (post.shape != pre.shape or mask is None or mask.shape != pre.shape or sia_vector is None
                or sia_vector.shape != (len(pre), 2) or not torch.isfinite(sia_vector).all()):
            raise ValueError('Expected paired images, a common mask and finite physical SIA vectors')
        if center_role is None or center_role.shape != (len(pre),) or center_role.dtype != torch.bool:
            raise ValueError('Expected a boolean training role for each eye')
        center_role = center_role.to(pre.device)
        known = pre_mask.bool()
        common = mask.bool() & known
        target = sia_vector.to(pre)
        c_rows = center_role.nonzero(as_tuple=True)[0]
        r_rows = (~center_role).nonzero(as_tuple=True)[0]
        zero = pre.new_zeros(())
        c_image, c_q, r_image, r_q = zero, zero, zero, zero
        if len(c_rows):
            center = self.center(pre[c_rows], clinical[c_rows], known[c_rows])
            # Replace invalid targets before computing squares, including when invalid values are NaN.
            observed = common[c_rows]
            error = torch.where(observed, center.center_image - post[c_rows], 0.) * self.image_scale
            c_image = masked_mse(error, torch.zeros_like(error), observed)
            c_q = F.mse_loss(center.center_q, target[c_rows])
        if len(r_rows):
            time = torch.rand(len(r_rows), device=pre.device, dtype=pre.dtype) if t is None else t.to(pre)[r_rows]
            if time.shape != (len(r_rows),) or not torch.isfinite(time).all() or ((time < 0) | (time > 1)).any():
                raise ValueError('Expected one finite flow time in [0,1] per residual eye')
            if noise is not None:
                if len(noise) != 2 or noise[0].shape != pre.shape or noise[1].shape != target.shape:
                    raise ValueError('Explicit sources must match the full image and SIA batch shapes')
                noise = tuple(value.to(pre)[r_rows] for value in noise)
            r_image, r_q = self.residual_losses(pre[r_rows], post[r_rows], target[r_rows], clinical[r_rows],
                                                known[r_rows], common[r_rows], time, noise)
        fraction = len(c_rows) / len(pre)
        image_loss = fraction * c_image + (1 - fraction) * r_image
        vector_loss = fraction * c_q + (1 - fraction) * r_q
        loss = image_loss + fraction * self.lambda_sia * c_q + (1 - fraction) * r_q
        return dict(loss=loss, loss_image=image_loss, loss_sia=vector_loss, loss_residual=r_image + r_q,
                    loss_center_image=c_image, loss_center_vector=c_q,
                    loss_residual_image=r_image, loss_residual_vector=r_q)

    @torch.no_grad()
    def sample(self, pre, clinical=None, noise=None, steps=None, method=None, pre_mask=None):
        self.validate_condition(pre, clinical, pre_mask)
        center = self.center(pre, clinical, pre_mask)
        return dict(pred=center.center_image, sia_vector=center.center_q, sia=center.center_q.norm(dim=-1))

    @torch.no_grad()
    def prepare_residual_condition(self, pre, clinical, pre_mask):
        self.validate_condition(pre, clinical, pre_mask)
        return self.residual.prepare(self.center(pre, clinical, pre_mask))

    @torch.no_grad()
    def sample_residual_from_condition(self, condition, image_noise, vector_noise):
        """Return one physical-D branch; the paired branch is its exact additive inverse."""
        if image_noise.shape != condition.center_image.shape or vector_noise.shape != condition.center_q.shape:
            raise ValueError('Residual sources do not match the conditioned image and vector shapes')
        image = torch.where(condition.pre_mask, image_noise.to(condition.center_image), 0.)
        q = vector_noise.to(condition.center_q)
        for index in range(DISTRIBUTION_STEPS):
            time = q.new_full((len(q),), index / DISTRIBUTION_STEPS)
            image_velocity, q_velocity = self.residual(image, q, time, condition)
            image = image + image_velocity / DISTRIBUTION_STEPS
            q = q + q_velocity / DISTRIBUTION_STEPS
        return image, q

    @torch.no_grad()
    def sample_residual(self, pre, clinical, pre_mask, image_noise, vector_noise):
        condition = self.prepare_residual_condition(pre, clinical, pre_mask)
        return self.sample_residual_from_condition(condition, image_noise, vector_noise)
