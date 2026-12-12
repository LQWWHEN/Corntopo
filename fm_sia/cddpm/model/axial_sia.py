"""Preoperative spatial-moment readout of the physical double-angle SIA vector."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from model.fm_sia import JointFlowMatching
from model.fm_common import masked_mse, ode_step


def axial_weights(feature):
    """Mean, x²-y² and 2xy weights, normalized on a centered circular aperture.

    x points right and y points up. The two quadratic weights are the real
    and imaginary parts of r² exp(2i theta). This readout preserves spatial
    orientation information; the ordinary CNN itself is not equivariant.
    """
    h, w = feature.shape[-2:]
    yy, xx = torch.meshgrid(1-2*(torch.arange(h, device=feature.device, dtype=feature.dtype)+.5)/h,
                            2*(torch.arange(w, device=feature.device, dtype=feature.dtype)+.5)/w-1, indexing='ij')
    aperture = (xx.square()+yy.square() <= 1).to(feature.dtype)
    weights = torch.stack((aperture, (xx.square()-yy.square())*aperture, 2*xx*yy*aperture))
    return weights / weights.abs().sum((-2, -1), keepdim=True).clamp_min(1)


def axial_moments(feature):
    weights = axial_weights(feature)
    return torch.einsum('bchw,khw->bkc', feature, weights).flatten(1)


class AxialSIAFlowMatching(JointFlowMatching):
    integrates_power_change = False

    def __init__(self, condition_encoder, unet, sia_mean, sia_std, *, feature_fusion='lab',
                 clinical_vector_indices=None, clinical_vector_mean=None, clinical_vector_std=None,
                 image_loss_units='normalized', image_scale=1., image_harmonic_weight=0., **kwargs):
        super().__init__(condition_encoder, unet, sia_mean, sia_std, sia_mode='vector', **kwargs)
        if image_loss_units not in ('normalized', 'diopter') or not math.isfinite(image_scale) or image_scale <= 0:
            raise ValueError('Invalid image loss units or training-fold image scale')
        self.image_loss_multiplier = (image_scale/self.sia_ref)**2 if image_loss_units == 'diopter' else 1.
        if not math.isfinite(image_harmonic_weight) or image_harmonic_weight < 0:
            raise ValueError('Image harmonic weight must be finite and nonnegative')
        self.image_harmonic_weight = image_harmonic_weight
        if feature_fusion not in ('lab', 'preop_frame'):
            raise ValueError('Unknown axial feature fusion')
        self.feature_fusion = feature_fusion
        if feature_fusion == 'preop_frame':
            if clinical_vector_indices is None or len(clinical_vector_indices) != 2:
                raise ValueError('Preoperative frame needs two ordered clinical vector indices')
            self.clinical_vector_indices = list(clinical_vector_indices)
            self.register_buffer('pre_vector_mean', torch.as_tensor(clinical_vector_mean, dtype=torch.float32))
            self.register_buffer('pre_vector_std', torch.as_tensor(clinical_vector_std, dtype=torch.float32))
        if unet.sia_interaction is not None:
            raise ValueError('Axial direct SIA requires an image-only UNet')
        clinical_width = (unet.clinical_encoder.feature_embedding.shape[1]
                          if unet.clinical_encoder is not None else 0)
        self.sia_readout = nn.Sequential(nn.Linear(3*512+clinical_width, 128), nn.SiLU(), nn.Linear(128, 2))
        nn.init.zeros_(self.sia_readout[-1].weight)
        with torch.no_grad():
            self.sia_readout[-1].bias.copy_(self.sia_mean)

    def sia_features(self, condition_features, clinical):
        if self.feature_fusion == 'preop_frame':
            pre_vector = clinical[:, self.clinical_vector_indices]*self.pre_vector_std+self.pre_vector_mean
            feature = preoperative_frame_moments(condition_features[-1], pre_vector)
        else:
            feature = axial_moments(condition_features[-1])
        if self.unet.clinical_encoder is not None:
            embedding, _ = self.unet.clinical_encoder(clinical)
            feature = torch.cat((feature, embedding), dim=1)
        return feature

    def predict_sia(self, condition_features, clinical):
        return self.sia_readout(self.sia_features(condition_features, clinical))

    def sia_mask_argument(self, pre_mask):
        return {}

    def forward(self, pre, post, sia_vector=None, clinical=None, mask=None, t=None,
                noise=None, sia_magnitude=None):
        batch = pre.shape[0]
        if sia_vector is None or sia_vector.shape != (batch, 2) or not torch.isfinite(sia_vector).all():
            raise ValueError('sia_vector must be finite [B,2] in physical D')
        t = torch.rand(batch, device=pre.device, dtype=pre.dtype) if t is None else t.to(pre)
        if t.shape != (batch,) or not torch.isfinite(t).all() or ((t < 0) | (t > 1)).any():
            raise ValueError('Invalid time')
        cond = self.condition_encoder(pre)
        q = self.predict_sia(cond, clinical)
        target = sia_vector.to(pre)
        tau = t[:, None, None, None]
        velocity = self.unet((1-tau)*pre+tau*post, t, cond, clinical=clinical)
        normalized_image_loss = masked_mse(velocity, post-pre, mask)
        # A difference cancels the min-max offset. Convert velocity error back
        # to D before squaring; the reference D is shared with both SIA terms.
        image_loss = self.image_loss_multiplier*normalized_image_loss
        extra_logs = {}
        if self.image_harmonic_weight > 0:
            from model.corneal_harmonics import annular_harmonic_loss
            harmonic_loss = annular_harmonic_loss(velocity, post-pre, mask)
            image_loss = image_loss+self.image_harmonic_weight*harmonic_loss
            extra_logs['loss_image_harmonic'] = harmonic_loss
        vector_loss = F.huber_loss(q/self.sia_ref, target/self.sia_ref, delta=self.huber_delta)
        magnitude_loss = F.l1_loss(q.norm(dim=-1)/self.sia_ref, target.norm(dim=-1)/self.sia_ref)
        return dict(loss=image_loss+self.lambda_vector*vector_loss+self.lambda_sia*magnitude_loss,
                    loss_image=image_loss, loss_vector=vector_loss, loss_sia=magnitude_loss,
                    loss_image_normalized=normalized_image_loss,
                    velocity_pred=velocity, q_clean=q, sia_clean=q.norm(dim=-1), t=t, **extra_logs)

    def prepare_image_condition(self, condition, clinical, pre_mask):
        if hasattr(self.unet, 'prepare_condition'):
            return self.unet.prepare_condition(condition, clinical)
        return condition

    @torch.no_grad()
    def sample(self, pre, clinical=None, noise=None, steps=None, method=None, pre_mask=None, tomography=None):
        steps = self.sample_steps if steps is None else steps
        if steps < 1:
            raise ValueError('steps must be positive')
        cond = self.condition_encoder(pre) if tomography is None else self.condition_encoder(pre, tomography)
        q = self.predict_sia(cond, clinical, **self.sia_mask_argument(pre_mask))
        image_cond = self.prepare_image_condition(cond, clinical, pre_mask)
        def field(state, time):
            t = pre.new_full((pre.shape[0],), time)
            return (self.unet(state[0], t, image_cond, clinical=clinical),)
        initial = torch.zeros_like(pre) if self.integrates_power_change else pre
        state = (initial,)
        for k in range(steps):
            state = ode_step(field, state, k/steps, 1/steps, method or self.method)
        image = pre + state[0] if self.integrates_power_change else state[0]
        return dict(pred=image, sia_vector=q, sia=q.norm(dim=-1), sia_state=(q-self.sia_mean)/self.sia_std)


def preoperative_frame_moments(feature, pre_vector):
    """Condition spatial quadrupole moments on the preoperative flat meridian.

    Raw map rows increase upwards (the renderer uses origin='lower'). Both
    angular moments use the SAME radial normalization, so a rotation is a
    rotation of a two-component quadrupole, not of differently scaled values.
    No image resampling or trainable parameters; world-frame tokens remain.
    """
    h, w = feature.shape[-2:]
    yy, xx = torch.meshgrid(2*(torch.arange(h, device=feature.device, dtype=feature.dtype)+.5)/h-1,
                            2*(torch.arange(w, device=feature.device, dtype=feature.dtype)+.5)/w-1, indexing='ij')
    r2 = xx.square()+yy.square()
    aperture = (r2 <= 1).to(feature.dtype)
    radial_norm = (r2*aperture).sum().clamp_min(1)
    weights = torch.stack((aperture/aperture.sum().clamp_min(1),
                           (xx.square()-yy.square())*aperture/radial_norm,
                           2*xx*yy*aperture/radial_norm))
    moments = torch.einsum('bchw,khw->bkc', feature, weights)
    mean, cosine, sine = moments.unbind(1)
    length = pre_vector.norm(dim=-1)
    known = length > 1e-6
    denom = length.clamp_min(1e-6)
    c = torch.where(known, pre_vector[:, 0]/denom, torch.ones_like(length))[:, None]
    s = torch.where(known, pre_vector[:, 1]/denom, torch.zeros_like(length))[:, None]
    return torch.stack((mean, c*cosine+s*sine, -s*cosine+c*sine), dim=1).flatten(1)
