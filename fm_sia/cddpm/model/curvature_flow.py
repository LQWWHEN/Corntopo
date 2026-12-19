"""Preoperative Fourier coefficients for a masked two-scale dissipative power flow."""

import torch
from torch import nn
from torch.nn import functional as F

from model.conditional_fno import ConditionalFNO
from model.encoder import ConditionEncoder
from model.fm_common import masked_mse
from model.module_controls import removes
from model.polar_sia import IndividualChangePolarSIA, periodic_axis_loss


class PowerStencils(nn.Module):
    """Horizontal/vertical second differences, then their exact discrete transpose."""

    prefix_order = 12

    def __init__(self):
        super().__init__()
        derivative = torch.zeros(4, 1, 5, 5)
        segment = torch.zeros_like(derivative)
        for j, h in enumerate((1, 2)):
            row = 2 * j
            derivative[row, 0, 2, 2-h:3+h:h] = torch.tensor([1., -2., 1.])
            segment[row, 0, 2, 2-h:3+h] = 1.
            derivative[row+1] = derivative[row].transpose(-2, -1)
            segment[row+1] = segment[row].transpose(-2, -1)
        self.register_buffer('derivative', derivative, persistent=False)
        self.register_buffer('segment', segment, persistent=False)
        self.register_buffer('length', segment.sum((-2, -1)).view(1, 4, 1, 1), persistent=False)
        r = torch.arange(-6, 7, dtype=torch.float32)
        kernel = torch.exp(-.5 * (r / 2).square())
        kernel = torch.outer(kernel, kernel)
        self.register_buffer('gaussian', (kernel / kernel.sum())[None, None], persistent=False)

    def support(self, mask):
        # A hole between the center and an endpoint also breaks a two-pixel stencil.
        counts = F.conv2d(mask.to(self.segment), self.segment, padding=2)
        return (counts > self.length - .5).to(counts)

    def smooth(self, raw, known):
        both = torch.cat((raw * known, known), dim=0)
        numerator, denominator = F.conv2d(both, self.gaussian, padding=6).chunk(2)
        return known * numerator / denominator.clamp_min(1e-8)

    def weights(self, logits, known, mode):
        valid = self.support(known)
        rate = logits.sigmoid()
        if mode == 'pooled':
            total = valid.sum((-2, -1), keepdim=True)
            rate = (rate * valid).sum((-2, -1), keepdim=True) / total.clamp_min(1)
        elif mode == 'source':
            return None
        elif mode != 'local':
            raise ValueError('Unknown power flow mode')
        return valid * rate / 32

    def apply_rate(self, field, weights):
        diff = F.conv2d(field, self.derivative, padding=2)
        return F.conv_transpose2d(diff * weights, self.derivative, padding=2)

    def average_velocity(self, initial, weights, n, steps):
        """Mean velocity over Euler steps [0,n) via its binomial polynomial."""
        if weights is None:
            return initial
        prefix = n.reshape(-1, 1, 1, 1).to(initial)
        term = total = initial
        # For the symmetric operator ||A|| <= 2. Exchange uses its own higher order.
        for k in range(1, self.prefix_order + 1):
            term = self.apply_rate(term, weights) * ((k - prefix) / (steps * (k + 1)))
            total = total + term
        return total

    def integrate(self, initial, weights, steps):
        """Euler for r' = initial - A r. The reported map adds r to P+M."""
        if weights is None:
            return initial
        change = torch.zeros_like(initial)
        for _ in range(steps):
            change = change + (initial - self.apply_rate(change, weights)) / steps
        return change

    def error_terms(self, error_D, mask):
        # A length of 0.5 mm converts the two physical second derivatives to D.
        err = torch.where(mask.bool(), error_D, 0.)
        value = masked_mse(err, torch.zeros_like(err), mask)
        square = F.conv2d(err, self.derivative, padding=2).square()
        valid = self.support(mask)
        reduce = lambda z: z.reshape(z.shape[0], 2, -1).sum(-1)
        per_eye = reduce(square * valid) / reduce(valid).clamp_min(1)
        detail = (per_eye * per_eye.new_tensor([25.**2, 6.25**2])).mean()
        return value, detail


class CurvatureFlow(IndividualChangePolarSIA):
    """Match average velocities of the model's own prefixes to measured paired change."""

    def __init__(self, args, stats):
        encoder = ConditionEncoder()
        operator = ConditionalFNO(clinical_dim=len(args.conditions), clinical_embed_dim=args.clinical_embed_dim,
                                  fusion_method='film', modes=args.fno_modes, hidden_channels=args.fno_hidden_channels,
                                  n_layers=args.fno_layers, domain_padding=args.fno_domain_padding, out_channels=5)
        # One preoperative coefficient evaluation serves the entire autonomous trajectory.
        del operator.time_emb, operator.time_projection
        sia, image = stats['sia'], stats['image']
        super().__init__(encoder, operator, sia['mean'], sia['std'], mean_change=image['mean_change'],
                         initial_magnitude=sia['polar_median_magnitude'], initial_phase=sia['polar_initial_phase'],
                         sample_steps=args.sample_steps, method=args.ode_solver, lambda_sia=args.lambda_sia,
                         lambda_axis=args.lambda_axis, axis_min_magnitude=args.axis_loss_min_magnitude,
                         sia_ref=args.sia_ref, image_loss_units='diopter', image_scale=image['scale'])
        self.scale = float(image['scale'])
        self.mode = args.curvature_flow
        self.module_control = getattr(args, 'module_control', 'none')
        self.paired_polar = getattr(args, 'paired_polar_loss', False)
        self.optical_neighbours = getattr(args, 'optical_neighbour_loss', False)
        self.paired_shape = getattr(args, 'paired_shape_loss', False)
        self.grid = PowerStencils()

    def clinical_prediction(self, features, clinical, pre, known, training_reference):
        return self.predict_polar(features, clinical)

    def fields(self, pre, clinical, pre_mask, training_reference=None):
        known = pre_mask.to(pre)
        pre = torch.where(known.bool(), pre, 0.)
        reference = pre + self.reference(pre, known)
        features = self.condition_encoder(pre)
        polar = self.clinical_prediction(features, clinical, pre, known, training_reference)
        spatial = self.unet.prepare_condition(features, clinical)
        coeff = self.unet.velocity(torch.cat((reference, spatial), dim=1))
        source = self.grid.smooth(coeff[:, :1], known)
        weights = self.grid.weights(coeff[:, 1:], known, self.mode)
        return reference, source, weights, polar

    def dynamics(self, pre, clinical, pre_mask, training_reference=None):
        reference, source, weights, polar = self.fields(pre, clinical, pre_mask, training_reference)
        initial = source if weights is None else source - self.grid.apply_rate(reference * self.scale, weights)
        return reference, initial, weights, polar

    def forward(self, pre, post, sia_vector=None, clinical=None, mask=None, t=None,
                noise=None, sia_magnitude=None, pre_mask=None, training_reference=None):
        batch = pre.shape[0]
        if t is None:
            n = torch.randint(1, self.sample_steps + 1, (batch,), device=pre.device)
        else:
            n = (t.to(pre) * self.sample_steps).ceil().clamp(1, self.sample_steps)
        context = None if self.paired_polar or self.optical_neighbours else training_reference
        if self.paired_shape and self.training:
            if context is None:
                raise ValueError('Shape supervision requires patient-excluded support and eye side')
            context = context[:, :-1]
        reference, initial, weights, (q, magnitude, phase) = self.dynamics(pre, clinical, pre_mask, context)
        velocity_D = self.grid.average_velocity(initial, weights, n, self.sample_steps)
        target_D = (post - reference) * self.scale
        value, detail = self.grid.error_terms(velocity_D - target_D, mask)
        image_loss = value if removes(self.module_control, 'without_detail') else value + detail
        if self.paired_shape and self.training:
            from model.shape_concordance import paired_shape_loss
            image_loss = image_loss + .25 * paired_shape_loss(velocity_D, target_D, pre, mask, training_reference)
        target = sia_vector.to(pre)
        if self.paired_polar:
            from model.paired_polar import paired_polar_loss
            radial, axis = paired_polar_loss(magnitude, phase, target, training_reference,
                                             self.sia_ref, self.axis_min_magnitude)
        elif self.optical_neighbours:
            from model.optical_neighbours import neighbour_loss
            radial, axis = neighbour_loss(magnitude, phase, target, training_reference,
                                          self.sia_ref, self.axis_min_magnitude)
        else:
            radial = F.l1_loss(magnitude / self.sia_ref, target.norm(dim=-1) / self.sia_ref)
            axis = periodic_axis_loss(phase, target, self.axis_min_magnitude)
        return dict(loss=image_loss + self.lambda_sia * radial + self.lambda_axis * axis,
                    loss_image=image_loss, loss_image_normalized=value / self.scale**2,
                    loss_power_value=value, loss_power_detail=detail, loss_sia=radial, loss_axis=axis,
                    velocity_pred=velocity_D / self.scale, q_clean=q, sia_clean=magnitude, t=n / self.sample_steps)

    @torch.no_grad()
    def sample(self, pre, clinical=None, noise=None, steps=None, method=None, pre_mask=None):
        if (method or self.method) != 'euler':
            raise ValueError('The registered curvature flow integrates with Euler')
        reference, initial, weights, (q, magnitude, _) = self.dynamics(pre, clinical, pre_mask)
        change = self.grid.integrate(initial, weights, steps or self.sample_steps)
        return dict(pred=reference + change / self.scale, sia_vector=q, sia=magnitude,
                    sia_state=(q - self.sia_mean) / self.sia_std)
