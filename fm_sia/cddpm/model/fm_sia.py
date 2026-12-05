"""Joint FRONT image / SIA flow: vector (2D) or direct magnitude (1D)."""
import hashlib
import math
import torch
from torch import nn
from torch.nn import functional as F
from model.fm_common import masked_mse, ode_step


def fixed_sia_noise(labels, seed=42, sample_index=0, state_dim=2):
    """Stable per-label CPU RNG; invariant to batch order, size and device."""
    if not isinstance(state_dim, int) or state_dim < 1:
        raise ValueError("The flow state dimension must be a positive integer")
    values = []
    if torch.is_tensor(labels):
        labels = labels.detach().cpu().tolist()
    for label in labels:
        key = f"{seed}|{sample_index}|{label}".encode("utf-8")
        value = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (2**63-1)
        generator = torch.Generator(device="cpu").manual_seed(value)
        values.append(torch.randn(state_dim, generator=generator))
    return torch.stack(values)


class JointFlowMatching(nn.Module):
    def evaluation_source(self, labels, seed, sample_index):
        return fixed_sia_noise(labels, seed, sample_index, self.state_dim)

    def __init__(self, condition_encoder, unet, sia_mean, sia_std, sample_steps=100,
                 method="euler", lambda_vector=1.0, lambda_sia=0.1,
                 sia_ref=1.0, huber_delta=1.0, sia_mode="vector", lambda_scalar=1.0,
                 zero_induced_source=False, subtract_source_velocity=False, transported_radius=False,
                 image_to_sia_scale=None, optical_residual=False):
        super().__init__()
        self.condition_encoder, self.unet = condition_encoder, unet
        if sia_mode not in ('vector', 'scalar'):
            raise ValueError("sia_mode must be vector or scalar")
        self.sia_mode = sia_mode
        if zero_induced_source and sia_mode != 'vector':
            raise ValueError("Physical zero SIA source requires a vector flow")
        self.zero_induced_source = zero_induced_source
        if subtract_source_velocity and (zero_induced_source or sia_mode != 'vector'):
            raise ValueError("Source subtraction requires a Gaussian vector source")
        self.subtract_source_velocity = subtract_source_velocity
        if transported_radius and not zero_induced_source:
            raise ValueError("Transported radius uses the physical zero source")
        self.transported_radius = transported_radius
        self.image_to_sia_scale = image_to_sia_scale
        self.optical_residual = optical_residual
        if optical_residual and (image_to_sia_scale is None or zero_induced_source):
            raise ValueError("Optical residual flow requires an image scale and a Gaussian vector source")
        if image_to_sia_scale is not None:
            if sia_mode != 'vector' or transported_radius or not math.isfinite(image_to_sia_scale) or image_to_sia_scale <= 0:
                raise ValueError("Optical velocity coupling requires two SIA components and a positive image scale")
            self.uses_preoperative_mask = True
        self.state_dim = 1 if sia_mode == 'scalar' else 2
        mean, std = torch.as_tensor(sia_mean, dtype=torch.float32), torch.as_tensor(sia_std, dtype=torch.float32)
        if mean.shape != (self.state_dim,) or std.shape != (self.state_dim,) or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
            raise ValueError(f"SIA normalization requires finite length-{self.state_dim} mean and positive std")
        active_weight = lambda_vector if sia_mode == 'vector' else lambda_scalar
        if not all(math.isfinite(v) for v in (active_weight, lambda_sia, sia_ref, huber_delta)) or sample_steps < 1 or active_weight <= 0 or lambda_sia < 0 or sia_ref <= 0 or huber_delta <= 0:
            raise ValueError("Invalid FM-SIA loss or sampler settings")
        if transported_radius:
            self.state_dim = 3
            mean = torch.cat((mean, mean.new_zeros(1)))
            std = torch.cat((std, std.new_tensor([sia_ref])))
        self.register_buffer("sia_mean", mean)
        self.register_buffer("sia_std", std)
        self.sample_steps, self.method = sample_steps, method
        self.lambda_vector, self.lambda_sia = lambda_vector, lambda_sia
        self.lambda_scalar = lambda_scalar
        self.sia_ref, self.huber_delta = sia_ref, huber_delta

    def conditions_and_center(self, clinical):
        return clinical, self.sia_mean

    def decode(self, z, center=None):
        q = (self.sia_mean if center is None else center) + self.sia_std*z
        if self.sia_mode == 'scalar':
            # Training uses this unprojected endpoint to retain gradients below 0 D.
            return None, q.squeeze(-1)
        if self.transported_radius:
            xy, radius = q[:, :2], q[:, 2].clamp_min(0)
            length = torch.linalg.vector_norm(xy, dim=-1)
            radius = torch.where(length > 1e-8, radius, 0.)
            return xy * (radius / length.clamp_min(1e-8))[:, None], radius
        return q, torch.linalg.vector_norm(q, dim=-1)

    def initial_sia_state(self, noise, center=None):
        if self.zero_induced_source:
            center = self.sia_mean if center is None else center
            return (-center / self.sia_std).to(noise).expand_as(noise)
        return noise

    def optical_reader(self, pre_mask):
        from model.optical_modes import optical_basis
        reader, _ = optical_basis(pre_mask)
        # A cos(2θ) + B sin(2θ) describes the steep meridian. The full
        # flat-axis cylinder vector is (-2A, -2B), reported in diopters.
        return reader * (-2 * self.image_to_sia_scale)

    def forward(self, pre, post, sia_vector=None, clinical=None, mask=None, t=None, noise=None,
                sia_magnitude=None, pre_mask=None, training_reference=None):
        batch = pre.shape[0]
        if self.sia_mode == 'vector':
            if sia_vector is None or sia_vector.shape != (batch, 2) or not torch.isfinite(sia_vector).all():
                raise ValueError("sia_vector must be finite [B,2] in physical X/Y units (D)")
            physical = sia_vector.to(pre)
            s_true = torch.linalg.vector_norm(physical, dim=-1)
        else:
            if sia_magnitude is None or sia_magnitude.shape not in ((batch,), (batch, 1)) or not torch.isfinite(sia_magnitude).all() or (sia_magnitude < 0).any():
                raise ValueError("sia_magnitude must be finite nonnegative [B] or [B,1] in D")
            physical = sia_magnitude.to(pre).reshape(batch, 1)
            s_true = physical[:, 0]
        t = torch.rand(batch, device=pre.device, dtype=pre.dtype) if t is None else t.to(pre)
        if self.transported_radius:
            # Consume the same training draws as the two-coordinate zero-source parent.
            if noise is None:
                noise = F.pad(torch.randn_like(physical), (0, 1))
            physical = torch.cat((physical, s_true[:, None]), dim=-1)
        noise = torch.randn_like(physical) if noise is None else noise.to(pre)
        if t.shape != (batch,) or noise.shape != (batch, self.state_dim) or not torch.isfinite(t).all() or not torch.isfinite(noise).all() or ((t < 0) | (t > 1)).any():
            raise ValueError("Invalid time or noise shape")
        # Keep the parent's RNG schedule when comparing the two source states.
        clinical, center = self.conditions_and_center(clinical)
        if training_reference is not None:
            center = training_reference
        noise = self.initial_sia_state(noise, center)
        if self.optical_residual:
            # This target offset is in D. Only the training pair defines it.
            observed_optics = (self.optical_reader(mask) * (post - pre)).sum((-2, -1))
            center = center + observed_optics
        z1 = (physical-center)/self.sia_std
        xt = (1-t[:, None, None, None])*pre + t[:, None, None, None]*post
        zt = (1-t[:, None])*noise + t[:, None]*z1
        vx, vz = self.unet(xt, t, self.condition_encoder(pre), clinical=clinical, sia_state=zt)
        if self.image_to_sia_scale is not None and not self.optical_residual:
            vz = vz + (self.optical_reader(pre_mask) * vx).sum((-2, -1)) / self.sia_std
        if self.subtract_source_velocity:
            vz = vz - noise
        loss_image = masked_mse(vx, post-pre, mask)
        target_velocity = z1-noise
        if self.transported_radius:
            loss_state = F.mse_loss(vz[:, :2], target_velocity[:, :2])
            loss_radius = F.mse_loss(vz[:, 2], target_velocity[:, 2])
        else:
            loss_state = F.mse_loss(vz, target_velocity)
        # One-step endpoint estimate; final evaluation always integrates the ODE.
        z_clean = zt + (1-t[:, None])*vz
        q_clean, s_clean = self.decode(z_clean, center)
        loss_sia = F.huber_loss((s_clean-s_true)/self.sia_ref,
                               torch.zeros_like(s_true), delta=self.huber_delta)
        weight = self.lambda_vector if self.sia_mode == 'vector' else self.lambda_scalar
        loss = loss_image + weight*loss_state + self.lambda_sia*loss_sia
        result = dict(loss=loss, loss_image=loss_image, loss_sia=loss_sia,
                      velocity_pred=vx, sia_velocity_pred=vz, sia_clean=s_clean, t=t)
        result['loss_vector' if self.sia_mode == 'vector' else 'loss_scalar'] = loss_state
        if self.transported_radius:
            result.update(loss=loss + loss_radius, loss_radius_velocity=loss_radius)
        if self.sia_mode == 'vector':
            result['sia_vector_clean'] = q_clean
        return result

    @torch.no_grad()
    def sample(self, pre, clinical=None, noise=None, steps=None, method=None, pre_mask=None):
        steps = self.sample_steps if steps is None else steps
        if steps < 1:
            raise ValueError("steps must be positive")
        z0 = torch.randn(pre.shape[0], self.state_dim, device=pre.device, dtype=pre.dtype) if noise is None else noise.to(pre)
        if z0.shape != (pre.shape[0], self.state_dim) or not torch.isfinite(z0).all():
            raise ValueError(f"Initial noise must be finite [B,{self.state_dim}]")
        clinical, center = self.conditions_and_center(clinical)
        z0 = self.initial_sia_state(z0, center)
        cond = self.condition_encoder(pre)
        reader = self.optical_reader(pre_mask) if self.image_to_sia_scale is not None else None
        def field(state, time):
            t = pre.new_full((pre.shape[0],), time)
            vx, vz = self.unet(state[0], t, cond, clinical=clinical, sia_state=state[1])
            if reader is not None and not self.optical_residual:
                vz = vz + (reader * vx).sum((-2, -1)) / self.sia_std
            if self.subtract_source_velocity:
                vz = vz - z0
            return vx, vz
        state = (pre, z0)
        for k in range(steps):
            state = ode_step(field, state, k/steps, 1/steps, method or self.method)
        endpoint = state[1]
        result = dict(pred=state[0])
        if reader is not None:
            optics = (reader * (state[0] - pre)).sum((-2, -1))
            result['optical_sia_vector'] = optics
            result['optical_resolved'] = reader.abs().sum((1, 2, 3)) > 0
            if self.optical_residual:
                endpoint = endpoint + optics / self.sia_std
        q, s = self.decode(endpoint, center)
        result.update(sia=s, sia_state=endpoint)
        if self.sia_mode == 'vector':
            result['sia_vector'] = q
        else:
            # Physical output is nonnegative; keep raw values for diagnostics.
            result.update(sia=s.clamp_min(0), sia_unclipped=s)
        return result

    def inference(self, x, clinical=None, noise=None, pre_mask=None):
        if pre_mask is not None:
            return self.sample(x, clinical=clinical, noise=noise, pre_mask=pre_mask)
        return self.sample(x, clinical=clinical, noise=noise)


class EyeCenteredJointFlow(JointFlowMatching):
    """Model physical SIA residuals around a training-fold eye mean."""

    def __init__(self, *args, eye_index, eye_mean, eye_std, centers, **kwargs):
        super().__init__(*args, **kwargs)
        self.eye_index = eye_index
        self.register_buffer('eye_mean', torch.tensor(float(eye_mean)))
        self.register_buffer('eye_std', torch.tensor(float(eye_std)))
        self.register_buffer('eye_centers', torch.as_tensor(centers, dtype=torch.float32))
        if self.eye_centers.shape != (2, 2) or not torch.isfinite(self.eye_centers).all():
            raise ValueError('Expected training-fold OS and OD vector means in diopters')

    def conditions_and_center(self, clinical):
        index = self.eye_index
        eye = clinical[:, index] * self.eye_std + self.eye_mean
        center = self.eye_centers[(eye > 0).long()]
        return torch.cat((clinical[:, :index], clinical[:, index+1:]), dim=-1), center

