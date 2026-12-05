"""Joint image and SIA residual flow around a patient-conditioned reference."""
import torch
from torch import nn
from torch.nn import functional as F

from case_context import MIN_PATIENTS, N_KEYS, STABLE_AXIS_D, context_keys, spatial_descriptors
from model.fm_common import masked_mae, masked_mse, ode_step
from model.fm_sia import JointFlowMatching


class CaseContextFlow(JointFlowMatching):
    """Use fold aggregates at inference and subtract the whole patient at training."""

    uses_preoperative_mask = True
    uses_case_context = True

    def __init__(self, encoder, operator, args, stats):
        super().__init__(encoder, operator, stats['sia']['mean'], stats['sia']['std'],
                         sample_steps=args.sample_steps, method=args.ode_solver,
                         lambda_vector=args.lambda_vector, lambda_sia=args.lambda_sia, sia_ref=args.sia_ref)
        self.image_scale = stats['image']['scale']
        self.lambda_axis = args.lambda_axis
        self.training_support = None
        compiled = stats['case_context']
        for name in ('numerator', 'denominator', 'coverage', 'clinical_sum', 'clinical_count',
                     'spatial_fill', 'spatial_mean', 'spatial_std', 'directions'):
            # Fold aggregates are already present in checkpoint stats.
            self.register_buffer(name, torch.as_tensor(compiled[name]), persistent=False)
        self.patient_count = compiled['patients']
        self.stable_patient_count = compiled['stable_patients']
        self.query = nn.Sequential(nn.Linear(len(args.conditions) + 8, 32), nn.GELU(),
                                   nn.Linear(32, N_KEYS))
        nn.init.zeros_(self.query[-1].weight)
        nn.init.zeros_(self.query[-1].bias)
        # Add spatial and SIA-state conditioning without widening the parent's FNO.
        condition_width = operator.time_projection.out_features
        self.spatial_context = nn.Conv2d(4, condition_width, 1)
        self.sia_context = nn.Linear(2, condition_width)
        clinical_width = operator.clinical_encoder.feature_embedding.shape[1]
        self.sia_velocity = nn.Sequential(nn.Linear(512 + clinical_width + 3 + 2 + 2 + 1, 128),
                                          nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 2))
        h, w = self.coverage.shape
        yy, xx = torch.meshgrid(1 - 2 * (torch.arange(h) + .5) / h,
                                2 * (torch.arange(w) + .5) / w - 1, indexing='ij')
        moments = torch.stack((torch.ones_like(xx), xx.square() - yy.square(), 2 * xx * yy))
        self.register_buffer('state_moments', moments, persistent=False)

    def evaluation_source(self, labels, seed, sample_index):
        return torch.zeros(len(labels), self.state_dim)

    def context_weights(self, pre, clinical, pre_mask):
        spatial = spatial_descriptors(pre.double(), pre_mask.bool(), self.spatial_fill)
        descriptor, key = context_keys(spatial, clinical, self.spatial_mean, self.spatial_std, self.directions)
        return torch.softmax(key.log() + self.query(descriptor.to(pre)).to(key), dim=-1)

    def reference(self, weights, pre_mask, training_reference=None):
        """Contract all eight aggregate keys and remove excluded eyes if supplied."""
        shape = (-1, *self.coverage.shape)
        numerator = (weights @ self.numerator.flatten(1)).reshape(shape)
        denominator = (weights @ self.denominator.flatten(1)).reshape(shape)
        clinical = weights @ self.clinical_sum
        count = weights @ self.clinical_count
        coverage = self.coverage
        patients = self.patient_count
        stable_patients = self.stable_patient_count
        if training_reference is not None:
            if self.training_support is None:
                raise ValueError('Patient exclusion requires the ephemeral training support')
            change, valid, key, values = self.training_support.select(training_reference, weights.device)
            eye_weight = torch.einsum('br,ber->be', weights, key)
            numerator = numerator - torch.einsum('be,behw->bhw', eye_weight, change.to(weights))
            denominator = denominator - torch.einsum('be,behw->bhw', eye_weight, valid.to(weights))
            clinical = clinical - torch.einsum('be,bev->bv', eye_weight, values)
            count = count - eye_weight.sum(1)
            coverage = coverage - valid.any(1).long()
            patients = patients - 1
            stable_patients = stable_patients - values[:, :, -1].bool().any(1).long()
        supported = (coverage >= MIN_PATIENTS).reshape(-1, 1, *self.coverage.shape) & pre_mask.bool()
        change = torch.where(supported, (numerator / denominator.clamp_min(1e-8))[:, None], 0)
        magnitude = clinical[:, 0] / count.clamp_min(1e-8)
        direction = clinical[:, 1:3] / clinical[:, 3:].clamp_min(1e-8)
        direction_norm = direction.norm(dim=-1)
        stable = (patients >= MIN_PATIENTS) & (stable_patients >= MIN_PATIENTS) & (direction_norm > 1e-4)
        vector = torch.where(stable[:, None],
                             magnitude[:, None] * direction / direction_norm[:, None].clamp_min(1e-4), 0)
        return change / self.image_scale, vector, supported

    def encode_query(self, pre, clinical, pre_mask, change, supported):
        features = self.condition_encoder(pre)
        embedding, tokens = self.unet.clinical_encoder(clinical)
        conditioning = self.unet.clinical_fusion(self.unet.project_features(features), embedding, tokens)
        spatial = torch.cat((pre, pre_mask.to(pre), change, supported.to(pre)), dim=1)
        if conditioning.shape[-2:] != spatial.shape[-2:]:
            raise ValueError('FNO condition and context must share the native image grid')
        conditioning = conditioning + self.spatial_context(spatial)
        aperture = F.adaptive_avg_pool2d(pre_mask.to(pre), features[-1].shape[-2:])
        pooled = (features[-1] * aperture).sum((-2, -1)) / aperture.sum((-2, -1)).clamp_min(1e-8)
        return conditioning, torch.cat((pooled, embedding), dim=1)

    def velocity(self, image, sia, time, conditioning, embedding, anchor, pre_mask):
        vector = self.sia_context(sia + anchor / self.sia_ref)[:, :, None, None]
        image_velocity = self.unet(image, time, conditioning + vector)
        mask = pre_mask.to(image)
        moments = ((image * mask * self.state_moments).sum((-2, -1))
                   / mask.sum((-2, -1)).clamp_min(1))
        sia_velocity = self.sia_velocity(torch.cat((embedding, moments, sia,
                                                    anchor / self.sia_ref, time[:, None]), dim=1))
        return image_velocity * mask, sia_velocity

    def polar_losses(self, vector, target):
        target_magnitude = target.norm(dim=-1)
        magnitude = F.l1_loss(vector.norm(dim=-1) / self.sia_ref, target_magnitude / self.sia_ref)
        # Match the evaluator's float64 eligibility for a float32 workbook vector.
        stable = target.double().norm(dim=-1) >= STABLE_AXIS_D
        cosine = F.cosine_similarity(vector, target, dim=-1, eps=1e-4)
        return magnitude, ((1 - cosine) * stable).sum() / stable.sum().clamp_min(1)

    def forward(self, pre, post, sia_vector=None, clinical=None, mask=None, t=None, noise=None,
                sia_magnitude=None, pre_mask=None, training_reference=None):
        if self.training and training_reference is None:
            raise ValueError('Every training query must exclude all eyes of its patient')
        if pre_mask is None or mask is None:
            raise ValueError('Preoperative and common masks are required')
        if sia_vector is None or sia_vector.shape != (len(pre), 2) or not torch.isfinite(sia_vector).all():
            raise ValueError('Expected finite physical SIA vectors [B, 2]')
        t = torch.rand(len(pre), device=pre.device, dtype=pre.dtype) if t is None else t.to(pre)
        if t.shape != (len(pre),) or not torch.isfinite(t).all() or ((t < 0) | (t > 1)).any():
            raise ValueError('Invalid time')
        weights = self.context_weights(pre, clinical, pre_mask)
        change, anchor, supported = self.reference(weights, pre_mask, training_reference)
        change, anchor, target = change.to(pre), anchor.to(pre), sia_vector.to(pre)
        anchor_mag, anchor_axis = self.polar_losses(anchor, target)
        anchor_loss = masked_mae(pre + change, post, mask) + anchor_mag + anchor_axis
        change, anchor = change.detach(), anchor.detach()
        condition, embedding = self.encode_query(pre, clinical, pre_mask, change, supported)
        image_target = torch.where(mask.bool(), post - pre - change, 0)
        sia_target = (target - anchor) / self.sia_ref
        sia_state = t[:, None] * sia_target
        image_velocity, sia_velocity = self.velocity(t[:, None, None, None] * image_target, sia_state, t,
                                                     condition, embedding, anchor, pre_mask)
        physical = anchor + self.sia_ref * (sia_state + (1 - t[:, None]) * sia_velocity)
        image_loss = masked_mse(image_velocity, image_target, mask)
        vector_loss = F.mse_loss(sia_velocity, sia_target)
        magnitude, axis = self.polar_losses(physical, target)
        loss = image_loss + self.lambda_vector * vector_loss + self.lambda_sia * magnitude + self.lambda_axis * axis
        return dict(loss=loss + .25 * anchor_loss, loss_image=image_loss, loss_image_normalized=image_loss,
                    loss_vector=vector_loss, loss_sia=magnitude, loss_axis=axis, loss_context=anchor_loss,
                    q_clean=physical, sia_clean=physical.norm(dim=-1), velocity_pred=image_velocity, t=t)

    @torch.no_grad()
    def sample(self, pre, clinical=None, noise=None, steps=None, method=None, pre_mask=None,
               context_weights=None, reference_only=False):
        if pre_mask is None:
            raise ValueError('The preoperative mask is required')
        steps = self.sample_steps if steps is None else steps
        if steps < 1:
            raise ValueError('steps must be positive')
        if context_weights is None:
            weights = self.context_weights(pre, clinical, pre_mask)
        else:
            weights = context_weights.to(self.numerator)
            if (weights.shape != (len(pre), N_KEYS) or not torch.isfinite(weights).all()
                    or (weights < 0).any() or not torch.allclose(weights.sum(dim=1), weights.new_ones(len(pre)))):
                raise ValueError('Diagnostic context weights must be normalized nonnegative [B, 8] rows')
        change, anchor, supported = self.reference(weights, pre_mask)
        image, sia = torch.zeros_like(pre), torch.zeros_like(anchor).to(pre)
        change, anchor = change.to(pre), anchor.to(pre)
        if not reference_only:
            condition, embedding = self.encode_query(pre, clinical, pre_mask, change, supported)

            def field(state, time):
                t = pre.new_full((len(pre),), time)
                return self.velocity(*state, t, condition, embedding, anchor, pre_mask)

            for index in range(steps):
                image, sia = ode_step(field, (image, sia), index / steps, 1 / steps, method or self.method)
        vector = anchor + self.sia_ref * sia
        return dict(pred=torch.where(pre_mask.bool(), pre + change + image, 0),
                    sia_vector=vector, sia=vector.norm(dim=-1))
