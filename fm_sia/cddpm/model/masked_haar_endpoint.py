"""Point prediction with a shared coarse Fourier center and two detail paths."""

import math

from neuralop.models import FNO
import torch
from torch import nn
from torch.nn import functional as F

from model.fm_sia import JointFlowMatching
from model.masked_haar import coarse_moments, expand_coarse, haar_image_loss, make_haar_support
from model.masked_haar_detail import HaarDetailRefiner, ProjectedDenseDetailRefiner
from model.no import OperatorModule
from model.unet import ClinicalConditionEncoder, ClinicalFusion


COARSE_SIDE = 16
COARSE_WIDTH = 32


class CoarseEndpoint(OperatorModule):
    """Predict coarse physical residuals and the same SIA vector for either detail path."""

    def __init__(self, clinical_width):
        super().__init__()
        self.clinical = ClinicalConditionEncoder(4, clinical_width).global_encoder
        self.project = nn.Conv2d(5, COARSE_WIDTH, kernel_size=1)
        self.fusion = ClinicalFusion(COARSE_WIDTH, clinical_width, 'film')
        self.operator = FNO(n_modes=(8, 8), in_channels=COARSE_WIDTH, out_channels=COARSE_WIDTH,
                            hidden_channels=COARSE_WIDTH, n_layers=3, positional_embedding=None,
                            domain_padding=0.)
        self.image = nn.Conv2d(COARSE_WIDTH, 1, kernel_size=1)
        self.sia = nn.Sequential(nn.Linear(3 * (COARSE_WIDTH + 1) + clinical_width, 128),
                                 nn.SiLU(), nn.Linear(128, 2))
        for head in (self.image, self.sia[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        # Each eight-pixel block is centered at 3.5, 11.5, … on the native 128 grid.
        coordinates = (8 * torch.arange(COARSE_SIDE, dtype=torch.float32) + 3.5 - 64) / 64
        y, x = torch.meshgrid(-coordinates, coordinates, indexing='ij')
        self.register_buffer('coordinates', torch.stack((x, y))[None], persistent=False)
        self.register_buffer('moments', torch.stack((torch.ones_like(x), x.square() - y.square(), 2 * x * y))[None],
                             persistent=False)

    def forward(self, pre, reference, clinical, support):
        embedding = self.clinical(clinical)
        count = support.coarse_count.to(pre)
        pixels_per_cell = (pre.shape[-1] // COARSE_SIDE)**2
        coverage = count / pixels_per_cell
        fields = torch.cat((coarse_moments(pre, support), coarse_moments(reference, support), coverage,
                            self.coordinates.to(pre).expand(len(pre), -1, -1, -1)), dim=1)
        features = self.operator(self.fusion(self.project(fields), embedding, None))
        features = torch.where(count > 0, features, 0.)
        coarse_mean = torch.where(count > 0, self.image(features), 0.)
        # The three moments use measured preoperative coverage and the fixed scanner axes.
        weights = self.moments.to(features) * coverage
        weights = weights / weights.abs().sum((-2, -1), keepdim=True).clamp_min(1e-8)
        values = torch.cat((features, coarse_mean), dim=1)
        moments = torch.einsum('bchw,bkhw->bkc', values, weights).flatten(1)
        q = self.sia(torch.cat((moments, embedding), dim=1))
        return coarse_mean, features, q


class MaskedHaarEndpoint(JointFlowMatching):
    """Fit a single postoperative image and a physical doubled-angle SIA vector."""

    uses_preoperative_mask = True

    def __init__(self, args, stats):
        super().__init__(None, None, stats['sia']['mean'], stats['sia']['std'],
                         sample_steps=1, lambda_sia=args.lambda_sia)
        self.detail_kind = args.masked_haar_endpoint
        if self.detail_kind not in ('haar', 'dense'):
            raise ValueError('The endpoint requires a Haar or projected dense detail path')
        self.image_scale = float(stats['image']['scale'])
        mean_change = torch.as_tensor(stats['image']['mean_change'], dtype=torch.float32)
        if (not math.isfinite(self.image_scale) or self.image_scale <= 0 or mean_change.shape != (128, 128)
                or not torch.isfinite(mean_change).all()):
            raise ValueError('Expected a finite normalized fold reference and a positive image scale')
        self.register_buffer('mean_change', mean_change, persistent=False)
        self.coarse = CoarseEndpoint(args.clinical_embed_dim)
        refiner = HaarDetailRefiner if self.detail_kind == 'haar' else ProjectedDenseDetailRefiner
        self.detail = refiner(feature_channels=COARSE_WIDTH)

    def evaluation_source(self, labels, seed, sample_index):
        return torch.zeros(len(labels), self.state_dim)

    def endpoint(self, pre, clinical, pre_mask, *, coarse_only=False):
        if pre.ndim != 4 or pre.shape[1:] != (1, 128, 128) or not len(pre):
            raise ValueError('Expected a nonempty batch of native 128×128 FRONT inputs')
        if pre_mask is None or pre_mask.shape != pre.shape or clinical is None or clinical.shape != (len(pre), 4):
            raise ValueError('Expected the preoperative mask and four clinical conditions for every eye')
        support = make_haar_support(pre_mask, levels=3)
        known = support.pre_mask
        pre = torch.where(known, pre, 0.)
        reference = torch.where(known, pre + self.mean_change, 0.)
        coarse_mean, features, q = self.coarse(pre, reference, clinical, support)
        residual = expand_coarse(coarse_mean, support)
        if not coarse_only:
            residual = residual + self.detail(pre, coarse_mean, features, support)
        pred = reference + residual / self.image_scale
        return pred, q, support

    def forward(self, pre, post, sia_vector=None, clinical=None, mask=None, t=None, noise=None,
                sia_magnitude=None, pre_mask=None):
        if (post.shape != pre.shape or mask is None or mask.shape != pre.shape or sia_vector is None
                or sia_vector.shape != (len(pre), 2) or not torch.isfinite(sia_vector).all()):
            raise ValueError('Expected paired images, a common mask and finite physical SIA vectors')
        pred, q, support = self.endpoint(pre, clinical, pre_mask)
        observed = mask.bool() & support.pre_mask
        error = torch.where(observed, pred - post, 0.) * self.image_scale
        image = haar_image_loss(error, support, observed)
        sia_loss = F.mse_loss(q, sia_vector.to(q))
        return dict(loss=image.loss + self.lambda_sia * sia_loss, loss_image=image.loss, loss_sia=sia_loss,
                    loss_image_pixel=image.pixel_mse, loss_image_fine_unweighted=image.fine_mse)

    @torch.no_grad()
    def sample(self, pre, clinical=None, noise=None, steps=None, method=None, pre_mask=None, *, coarse_only=False):
        pred, q, _ = self.endpoint(pre, clinical, pre_mask, coarse_only=coarse_only)
        return dict(pred=pred, sia_vector=q, sia=q.norm(dim=-1))
