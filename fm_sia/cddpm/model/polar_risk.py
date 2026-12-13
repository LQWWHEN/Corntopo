"""Piecewise uniform SIA forecasts evaluated by linear and circular absolute distances."""
import math

import numpy as np
import torch
from torch import nn

from model.curvature_flow import CurvatureFlow


RADIAL = 32
ANGULAR = 36
TURN = 2 * math.pi
STEP = TURN / ANGULAR


def fit_bins(magnitude, stable_vectors, phase_origin):
    """Only call with the current training fold. The central angular bin straddles the origin."""
    scale = max(float(np.median(magnitude)), 1e-4)
    extent = max(2 * scale, float(np.max(magnitude)))
    edges = scale * np.expm1(np.linspace(0., np.log1p(extent / scale), RADIAL + 1))
    edges[-1] = extent
    radial = np.histogram(magnitude, edges)[0]
    angle = np.arctan2(stable_vectors[:, 1], stable_vectors[:, 0])
    coordinate = ((angle - phase_origin) / STEP + .5) % ANGULAR
    angular = np.histogram(coordinate, np.arange(ANGULAR + 1))[0]
    return dict(edges=edges.tolist(), radial=radial.tolist(), angular=angular.tolist())


class PolarRisk(nn.Module):
    """Compute exact bin integrals, including across the antipode of an axial direction."""

    def __init__(self, bins, origin):
        super().__init__()
        self.origin = float(origin)
        edges = torch.as_tensor(bins['edges'], dtype=torch.float64)
        width = edges.diff()
        center = edges[:-1] + .5 * width
        radial_distance = (center[:, None] - center).abs() + torch.diag(width / 3)
        index = torch.arange(ANGULAR, dtype=edges.dtype)
        half = ANGULAR // 2
        offset = (index[None, :] - index[:, None]) % ANGULAR
        arc_distance = torch.minimum(offset, ANGULAR - offset)
        arc_distance += ((offset == 0).double() - (offset == half).double()) / 3
        # Rows are probability bins. Columns represent their left boundaries.
        edge = (offset - .5) % ANGULAR
        phase = index * STEP + self.origin
        for name, value in dict(
            width=width, center=center, radial_distance=radial_distance, index=index, arc_distance=arc_distance,
            edge_distance=torch.minimum(edge, ANGULAR - edge),
            previous_half=((offset > 0) & (offset <= half)).double(),
            units=torch.stack((phase.cos(), phase.sin()), dim=-1),
            cumulative=torch.ones(RADIAL, RADIAL, dtype=edges.dtype).triu(),
        ).items():
            self.register_buffer(name, value, persistent=False)

    @staticmethod
    def score(prob, observed, distances):
        return (prob * (observed - .5 * (prob @ distances))).sum(-1)

    def scores(self, radial, angular, target, minimum):
        magnitude = target.norm(dim=-1)
        gap = (self.center - magnitude[:, None]).abs()
        observed = gap + (.5 * self.width - gap).clamp_min(0).square() / self.width
        radial_loss = self.score(radial, observed, self.radial_distance).mean()

        # Distances in bins of doubled angle. A quarter turn has unit loss.
        x, y = target.double().unbind(-1)
        u = (torch.atan2(y, x) - self.origin) / STEP
        offset = (u[:, None] - self.index) % ANGULAR
        d = torch.minimum(offset, ANGULAR - offset)
        observed = d + (.5 - d).clamp_min(0).square() - (.5 + d - ANGULAR / 2).clamp_min(0).square()
        stable = magnitude >= minimum
        terms = self.score(angular, observed, self.arc_distance) * (4 / ANGULAR)
        angular_loss = (terms * stable).sum() / stable.sum().clamp_min(1)
        return radial_loss.to(target), angular_loss.to(target)

    @torch.no_grad()
    def decide(self, radial, angular):
        """Minimize the continuous absolute risks, not just their values at bin centers."""
        cumulative = radial @ self.cumulative
        i = (cumulative < .5).sum(-1, keepdim=True)
        fraction = 1 - (cumulative.gather(1, i) - .5) / radial.gather(1, i)
        magnitude = (self.center[i] + (fraction - .5) * self.width[i]).squeeze(-1)

        # On each bin the angular risk is constant + linear*u + quadratic*u**2.
        linear = 2 * (angular @ self.previous_half) - 1
        quadratic = angular - angular.roll(ANGULAR // 2, dims=1)
        positive = quadratic > 0
        divisor = torch.where(positive, 2 * quadratic, 1.)
        u = torch.where(positive, (-linear / divisor).clamp(0, 1), 0.)
        risk = angular @ self.edge_distance + u * (linear + u * quadratic)
        best = risk.argmin(-1, keepdim=True)
        phase = self.origin + STEP * (best.double() + u.gather(1, best) - .5).squeeze(-1)
        q = magnitude[:, None] * torch.stack((phase.cos(), phase.sin()), dim=-1)
        return q, magnitude

    def means(self, radial, angular):
        magnitude = radial @ self.center
        direction = angular @ self.units
        phase = torch.atan2(direction[:, 1], direction[:, 0])
        phase = torch.where(direction.norm(dim=-1) > 1e-10, phase, self.origin)
        return magnitude[:, None] * torch.stack((phase.cos(), phase.sin()), dim=-1)


class PolarRiskFlow(CurvatureFlow):
    """Keep the source-only image path and replace the last two clinical logits."""

    def __init__(self, args, stats):
        super().__init__(args, stats)
        bins = stats['sia']['risk_bins']
        self.risk = PolarRisk(bins, stats['sia']['polar_initial_phase'])
        # Preserve the parent's image initialization and training random stream.
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            head = nn.Linear(self.sia_readout[-1].in_features, RADIAL + ANGULAR)
            head.weight.zero_()
            head.bias.copy_((head.bias.new_tensor(bins['radial'] + bins['angular']) + .5).log())
        self.sia_readout[-1] = head

    def clinical_prediction(self, features, clinical, pre, known, training_reference):
        logits = self.sia_readout(self.sia_features(features, clinical))
        radial, angular = logits.double().split((RADIAL, ANGULAR), dim=-1)
        return radial.softmax(-1), angular.softmax(-1)

    def forward(self, pre, post, sia_vector=None, clinical=None, mask=None, t=None,
                noise=None, sia_magnitude=None, pre_mask=None, training_reference=None):
        if t is None:
            n = torch.randint(1, self.sample_steps + 1, (pre.shape[0],), device=pre.device)
        else:
            n = (t.to(pre) * self.sample_steps).ceil().clamp(1, self.sample_steps)
        reference, source, _, probs = self.fields(pre, clinical, pre_mask)
        value, detail = self.grid.error_terms(source - (post - reference) * self.scale, mask)
        image = value + detail
        radial, axis = self.risk.scores(*probs, sia_vector.to(pre), self.axis_min_magnitude)
        radial = radial / self.sia_ref
        q, magnitude = self.risk.decide(*probs)
        return dict(loss=image + self.lambda_sia * radial + self.lambda_axis * axis,
                    loss_image=image, loss_image_normalized=value / self.scale**2,
                    loss_power_value=value, loss_power_detail=detail, loss_sia=radial, loss_axis=axis,
                    velocity_pred=source / self.scale, q_clean=q.to(pre), sia_clean=magnitude.to(pre),
                    t=n / self.sample_steps)

    @torch.no_grad()
    def sample(self, pre, clinical=None, noise=None, steps=None, method=None, pre_mask=None):
        if (method or self.method) != 'euler':
            raise ValueError('The source-only power flow uses the Euler endpoint')
        reference, source, _, probs = self.fields(pre, clinical, pre_mask)
        q, magnitude = self.risk.decide(*probs)
        q = q.to(pre)
        return dict(pred=reference + source / self.scale, sia_vector=q, sia=magnitude.to(pre),
                    sia_state=(q - self.sia_mean) / self.sia_std,
                    risk_mean_vector=self.risk.means(*probs), risk_masses=torch.cat(probs, dim=-1))
