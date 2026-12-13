"""Condition a native-grid power flow and a polar SIA head on radial harmonic integrals."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from model.fm_common import masked_mse
from model.fm_sia import JointFlowMatching
from model.polar_sia import periodic_axis_loss


KNOTS = 20
ORDER = 4
BASIS = 1 + 2 * ORDER
WIDTH = 24


class MeridianGrid(nn.Module):
    """Evaluate harmonics at the actual scanner samples, without a polar raster."""

    def __init__(self, chart_angle=0.):
        super().__init__()
        coord = (torch.arange(128, dtype=torch.float64) - 64) * .1
        y, x = torch.meshgrid(-coord, coord, indexing='ij')
        r = torch.sqrt(x.square() + y.square()).flatten()
        theta = torch.atan2(y, x).flatten() + chart_angle
        tents = (1 - (r[None, :] / .5 - torch.arange(KNOTS)[:, None]).abs()).clamp_min(0.)
        # The apex has an order-zero value only.
        angular = [torch.ones_like(theta)]
        for m in range(1, ORDER + 1):
            angular.extend([math.sqrt(2.) * (r > 0) * v for v in ((m * theta).cos(), (m * theta).sin())])
        basis = (torch.stack(angular)[:, None, :] * tents[None, :, :]).flatten(0, 1)
        self.register_buffer('basis', basis.float(), persistent=False)
        self.register_buffer('radius', (r / 6.4).float(), persistent=False)
        k = torch.arange(-3, 4).float()
        gaussian = torch.exp(-.5 * (k[:, None].square() + k[None, :].square()))
        self.register_buffer('kernel', (gaussian / gaussian.sum())[None, None], persistent=False)
        self.chart_angle = float(chart_angle)

    def integrate(self, fields):
        # B x pixels x channels -> B x (1,cos1,sin1,...,sin4) x rings x channels
        z = F.linear(fields.transpose(1, 2), self.basis)
        return z.unflatten(-1, (BASIS, KNOTS)).permute(0, 2, 3, 1)

    def support(self, valid):
        weights = self.integrate(valid)
        mass = torch.where(weights[:, :1] > 0, weights[:, :1], 1.)
        return valid, mass, weights[:, 1:] / mass

    def moments(self, fields, support):
        valid, mass, leakage = support
        z = self.integrate(fields * valid) / mass
        # Remove the order-zero response of an incomplete ring from every signed moment.
        return torch.cat((z[:, :1], z[:, 1:] - z[:, :1] * leakage), dim=1)

    def synthesize(self, coefficients, support):
        valid, _, _ = support
        values = F.linear(coefficients.flatten(1, 2).transpose(1, 2), self.basis.T)
        return values.transpose(1, 2) * valid

    def contrasts(self, power, mask):
        """Remove a support-normalized 0.1 mm Gaussian average from each input in D."""
        density = F.conv2d(mask, self.kernel, padding=3)
        total = F.conv2d(power.flatten(0, 1)[:, None], self.kernel, padding=3).view_as(power)
        return (power - total / density.clamp_min(1e-6)) * mask, density


class RingOperator(nn.Module):
    """Within each angular order share the radial and channel maps across sine and cosine."""

    def __init__(self):
        super().__init__()
        self.radial = nn.Parameter(torch.eye(KNOTS).repeat(ORDER + 1, 1, 1))
        self.channel = nn.Parameter(torch.empty(ORDER + 1, WIDTH, WIDTH))
        nn.init.normal_(self.channel, std=1 / math.sqrt(WIDTH))
        self.register_buffer('orders', (torch.arange(BASIS) + 1) // 2, persistent=False)

    def forward(self, z):
        radial = self.radial.index_select(0, self.orders)
        channels = self.channel.index_select(0, self.orders)
        return (radial @ z) @ channels


class MeridianEncoder(nn.Module):
    def __init__(self, fields):
        super().__init__()
        self.lift = nn.Linear(6, WIDTH)
        self.film = nn.Sequential(nn.Linear(fields, 48), nn.SiLU(), nn.Linear(48, 2 * WIDTH))
        self.global_maps = nn.ModuleList([RingOperator() for _ in range(2)])
        self.point_maps = nn.ModuleList([nn.Linear(WIDTH, WIDTH) for _ in self.global_maps])
        self.normalize = nn.ModuleList([nn.LayerNorm(WIDTH) for _ in self.global_maps])

    def forward(self, grid, pre, mean_D, scale, mask, clinical, support):
        power_D = torch.cat((pre * scale, mean_D), dim=1)
        detail, density = grid.contrasts(power_D, mask)
        radius = grid.radius.view_as(pre[0]).expand_as(pre)
        fields = torch.cat((pre, mean_D, detail, density, radius), dim=1).flatten(2).transpose(1, 2)
        gain, offset = self.film(clinical).unsqueeze(1).chunk(2, -1)
        h = self.lift(fields) * (1 + gain) + offset
        for integral, point, norm in zip(self.global_maps, self.point_maps, self.normalize):
            remote = grid.synthesize(integral(grid.moments(h, support)), support)
            h = h + F.silu(norm(point(h) + remote))
        return h, grid.moments(h, support), detail.flatten(2).transpose(1, 2)


class MeridianReadout(nn.Module):
    """Combine order zero with the second order relative to a training-fold direction."""

    def __init__(self, fields, median, phase):
        super().__init__()
        self.phase0 = float(phase)
        self.compress = nn.Sequential(nn.Linear(3 * WIDTH, 12), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(12 * KNOTS + fields, 64), nn.SiLU(), nn.Linear(64, 2))
        magnitude = max(float(median), 1e-6)
        with torch.no_grad():
            self.head[-1].weight.zero_()
            self.head[-1].bias.copy_(torch.tensor([magnitude + math.log(-math.expm1(-magnitude)), 0.]))

    def forward(self, z, clinical, chart_angle):
        phase0 = self.phase0 + 2 * chart_angle
        c, s = math.cos(phase0), math.sin(phase0)
        relative = torch.cat((z[:, 0], c * z[:, 3] + s * z[:, 4],
                              -s * z[:, 3] + c * z[:, 4]), dim=-1)
        raw = self.head(torch.cat((self.compress(relative).flatten(1), clinical), dim=-1))
        magnitude = F.softplus(raw[:, 0])
        phase = phase0 + raw[:, 1]
        vector = magnitude[:, None] * torch.stack((phase.cos(), phase.sin()), dim=1)
        return vector, magnitude, phase


class MeridianVelocity(nn.Module):
    """Evolve low angular orders while retaining fine scales through two observed carriers."""

    def __init__(self):
        super().__init__()
        self.context = nn.Linear(WIDTH, 8)
        self.source = RingOperator()
        self.to_power = nn.Linear(WIDTH, 1, bias=False)
        self.local_gains = nn.Linear(WIDTH, 2)
        self.controller = nn.Sequential(nn.Linear(8 + 1 + ORDER + 1, 32), nn.SiLU(),
                                        nn.Linear(32, 2 * (ORDER + 1)))
        for layer in (self.local_gains, self.to_power):
            nn.init.normal_(layer.weight, std=.01)
        nn.init.zeros_(self.local_gains.bias)

    def prepare(self, h, z, detail):
        fine = (self.local_gains(h).tanh() * detail).sum(-1, keepdim=True)
        return fine, self.to_power(self.source(z)), self.context(z[:, 0])

    def forward(self, grid, state_D, time, support, prepared):
        fine, source, context = prepared
        z = grid.moments(state_D, support)
        angular = z[:, 1:, :, 0].unflatten(1, (ORDER, 2))
        energies = angular.square().sum(2).transpose(1, 2)
        t = time[:, None, None].expand(-1, KNOTS, 1)
        inputs = torch.cat((context, z[:, 0], energies, t), -1)
        coefficients = self.controller(inputs).tanh().transpose(1, 2)
        gain, response = [p.index_select(1, self.source.orders).unsqueeze(-1)
                          for p in coefficients.chunk(2, 1)]
        v = (1 + .5 * time[:, None, None, None] * gain) * source - response * z
        return fine + grid.synthesize(v, support)


class MeridianFlow(JointFlowMatching):
    """Flow matching in diopters around the training fold's average change."""

    uses_preoperative_mask = True
    integrates_power_change = True

    def __init__(self, args, stats):
        fields = len(args.conditions)
        sia, image = stats['sia'], stats['image']
        super().__init__(MeridianEncoder(fields), MeridianVelocity(), sia['mean'], sia['std'],
                         sample_steps=args.sample_steps, method=args.ode_solver, lambda_sia=args.lambda_sia,
                         sia_ref=args.sia_ref)
        self.sia_head = MeridianReadout(fields, sia['polar_median_magnitude'], sia['polar_initial_phase'])
        self.grid = MeridianGrid()
        self.scale = float(image['scale'])
        self.lambda_axis = args.lambda_axis
        self.axis_min_magnitude = args.axis_loss_min_magnitude
        ref = torch.as_tensor(image['mean_change'], dtype=torch.float32)
        if ref.shape != (128, 128) or not torch.isfinite(ref).all() or not self.scale > 0:
            raise ValueError('Expected a finite native training-fold change and positive normalization scale')
        self.register_buffer('mean_change', ref, persistent=False)

    def prepare(self, pre, clinical, pre_mask):
        mask = pre_mask.to(pre)
        pre = torch.where(mask.bool(), pre, 0.)
        mean = self.mean_change * mask
        support = self.grid.support(mask.flatten(2).transpose(1, 2))
        h, z, detail = self.condition_encoder(self.grid, pre, mean * self.scale, self.scale, mask,
                                              clinical, support)
        polar = self.sia_head(z, clinical, self.grid.chart_angle)
        return pre + mean, support, self.unet.prepare(h, z, detail), polar

    def forward(self, pre, post, sia_vector=None, clinical=None, mask=None, t=None,
                noise=None, sia_magnitude=None, pre_mask=None):
        reference, support, prepared, (q, magnitude, phase) = self.prepare(pre, clinical, pre_mask)
        batch = pre.shape[0]
        if t is None:
            t = torch.rand(batch, device=pre.device, dtype=pre.dtype)
        t = t.to(pre).reshape(batch)
        target_D = torch.where(mask.bool(), (post - reference) * self.scale, 0.)
        state_D = t[:, None, None] * target_D.reshape(batch, -1, 1)
        velocity_D = self.unet(self.grid, state_D, t, support, prepared).reshape_as(pre)
        image = masked_mse(velocity_D, target_D, mask)
        vector = sia_vector.to(pre)
        radial = F.l1_loss(magnitude / self.sia_ref, vector.norm(dim=-1) / self.sia_ref)
        axis = periodic_axis_loss(phase, vector, self.axis_min_magnitude)
        return dict(loss=image + self.lambda_sia * radial + self.lambda_axis * axis,
                    loss_image=image, loss_image_normalized=image / self.scale**2,
                    loss_sia=radial, loss_axis=axis, velocity_pred=velocity_D / self.scale,
                    q_clean=q, sia_clean=magnitude, t=t)

    @torch.no_grad()
    def sample(self, pre, clinical=None, noise=None, steps=None, method=None, pre_mask=None):
        n = self.sample_steps if steps is None else steps
        if (method or self.method) != 'euler' or n < 1:
            raise ValueError('Meridian flow requires a positive Euler step count')
        reference, support, prepared, (q, magnitude, _) = self.prepare(pre, clinical, pre_mask)
        state = pre.new_zeros((pre.shape[0], pre.shape[-2] * pre.shape[-1], 1))
        for i in range(n):
            t = pre.new_full((pre.shape[0],), i / n)
            state = state + self.unet(self.grid, state, t, support, prepared) / n
        return dict(pred=reference + state.reshape_as(pre) / self.scale, sia_vector=q, sia=magnitude,
                    sia_state=(q - self.sia_mean) / self.sia_std)
