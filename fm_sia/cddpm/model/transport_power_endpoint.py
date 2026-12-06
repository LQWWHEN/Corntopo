"""A shared conditional Fourier model with matched power endpoint branches."""

import math

from neuralop.models import FNO
import torch
from torch import nn
from torch.nn import functional as F

from model.fm_sia import JointFlowMatching
from model.no import OperatorModule
from model.transport_endpoint_core import ENDPOINT_METHODS, TRANSPORT_STEPS, predict_endpoint, prepare_geometry
from model.transport_geometry import device_coordinates
from model.unet import ClinicalConditionEncoder, ClinicalFusion


class FrontConditionOperator(OperatorModule):
    """Produce a physical source, six coefficients, and an independent physical SIA vector."""

    def __init__(self, args):
        super().__init__()
        width = args.fno_hidden_channels
        self.clinical = ClinicalConditionEncoder(len(args.conditions), args.clinical_embed_dim).global_encoder
        self.project = nn.Conv2d(4, width, kernel_size=1)
        self.fusion = ClinicalFusion(width, args.clinical_embed_dim, 'film')
        self.operator = FNO(n_modes=tuple(args.fno_modes), in_channels=width, out_channels=width,
                            hidden_channels=width, n_layers=args.fno_layers,
                            positional_embedding=None, domain_padding=args.fno_domain_padding)
        self.coefficients = nn.Linear(5 * width, 6)
        self.source = nn.Conv2d(width, 1, kernel_size=1)
        self.sia = nn.Linear(5 * width + args.clinical_embed_dim, 2)
        for head in (self.coefficients, self.source, self.sia):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

        x, y = (torch.from_numpy(v).float() / 4. for v in device_coordinates((128, 128)))
        moments = torch.stack((torch.ones_like(x), x, y, x.square() - y.square(), 2 * x * y))
        self.register_buffer('coordinates', torch.stack((x, y))[None], persistent=False)
        self.register_buffer('moments', moments[None], persistent=False)

    def forward(self, pre, known, clinical):
        embedding = self.clinical(clinical)
        inputs = torch.cat((pre, known.to(pre), self.coordinates.to(pre).expand(len(pre), -1, -1, -1)), dim=1)
        features = self.operator(self.fusion(self.project(inputs), embedding, None))
        weights = self.moments.to(features) * known
        weights = weights / weights.abs().sum((-2, -1), keepdim=True).clamp_min(1e-8)
        moments = torch.einsum('bchw,bkhw->bkc', features, weights).flatten(1)
        return (self.coefficients(moments), self.source(features)[:, 0],
                self.sia(torch.cat((moments, embedding), dim=1)))


class TransportPowerEndpoint(JointFlowMatching):
    """Predict native postoperative FRONT and a doubled-angle SIA vector from preoperative inputs."""

    uses_preoperative_mask = True

    def __init__(self, args, stats):
        super().__init__(None, None, stats['sia']['mean'], stats['sia']['std'],
                         sample_steps=1, lambda_sia=args.lambda_sia)
        self.endpoint_kind = args.transport_power_endpoint
        if self.endpoint_kind not in ENDPOINT_METHODS:
            raise ValueError('Expected a transport, linear or additive endpoint')
        self.spatial_transport_steps = TRANSPORT_STEPS if self.endpoint_kind == 'transport' else 0
        image_stats = stats['image']
        self.image_scale, self.image_minimum = float(image_stats['scale']), float(image_stats['minimum'])
        mean_change = torch.as_tensor(image_stats['mean_change'], dtype=torch.float32)
        if (not math.isfinite(self.image_scale) or self.image_scale <= 0 or not math.isfinite(self.image_minimum)
                or mean_change.shape != (128, 128) or not torch.isfinite(mean_change).all()):
            raise ValueError('Expected finite training-fold normalization and a native mean change map')
        self.register_buffer('mean_change', mean_change, persistent=False)
        self.condition = FrontConditionOperator(args)
        self.clinical_count = len(args.conditions)

    def evaluation_source(self, labels, seed, sample_index):
        return torch.zeros(len(labels), self.state_dim)

    def endpoint_components(self, pre, clinical, pre_mask):
        """Return the point prediction and the physical components from the same forward pass."""
        if pre.ndim != 4 or pre.shape[1:] != (1, 128, 128) or not len(pre):
            raise ValueError('Expected a nonempty batch of native 128×128 FRONT inputs')
        if (pre_mask is None or pre_mask.shape != pre.shape or clinical is None
                or clinical.shape != (len(pre), self.clinical_count)):
            raise ValueError('Expected the preoperative mask and four clinical conditions for each eye')
        known = pre_mask.bool()
        pre = torch.where(known, pre, 0.)
        pre_D = pre[:, 0] * self.image_scale + self.image_minimum
        geometry = prepare_geometry(pre_D, known[:, 0])
        coefficients, source, q = self.condition(pre, known, clinical)
        end = predict_endpoint(geometry, coefficients, source, self.mean_change * self.image_scale,
                               method=self.endpoint_kind)
        # Assemble around the original normalized P+M to preserve its exact zero-correction output.
        delta_D = end.geometric_change_D + end.source_change_D
        pred = torch.where(known, pre + self.mean_change + delta_D[:, None] / self.image_scale, 0.)
        return pred, q, geometry, end

    def endpoint(self, pre, clinical, pre_mask):
        pred, q, _, _ = self.endpoint_components(pre, clinical, pre_mask)
        return pred, q

    def forward(self, pre, post, sia_vector=None, clinical=None, mask=None, t=None, noise=None,
                sia_magnitude=None, pre_mask=None):
        if (post.shape != pre.shape or mask is None or mask.shape != pre.shape or sia_vector is None
                or sia_vector.shape != (len(pre), 2) or not torch.isfinite(sia_vector).all()):
            raise ValueError('Expected paired images, a common mask and finite physical SIA vectors')
        pred, q = self.endpoint(pre, clinical, pre_mask)
        observed = mask.bool() & pre_mask.bool()
        error_D = torch.where(observed, pred - post, 0.) * self.image_scale
        counts = observed.flatten(1).sum(1)
        image = (error_D.square().flatten(1).sum(1) / counts.clamp_min(1)).sum()
        image = image / (counts > 0).sum().clamp_min(1)
        sia_loss = F.mse_loss(q, sia_vector.to(q))
        return dict(loss=image + self.lambda_sia * sia_loss, loss_image=image, loss_sia=sia_loss)

    @torch.no_grad()
    def sample(self, pre, clinical=None, noise=None, steps=None, method=None, pre_mask=None):
        pred, q = self.endpoint(pre, clinical, pre_mask)
        return dict(pred=pred, sia_vector=q, sia=q.norm(dim=-1))
