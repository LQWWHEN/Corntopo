"""Train-fold preprocessing for image-only and paired four-field SIA regression."""
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

from cohort import PROTOCOL, digest

DEEP = ('resnet18', 'convnextv2_atto', 'swin_tiny')
ASSETS = {'frozen_resnet18': 'resnet18-f37072fd.pth',
          'frozen_dinov2': 'dinov2_vits14_pretrain.pth'}


def encoder(method, assets, hashes):
    """Strictly load a local, pinned, publicly released visual encoder."""
    file = Path(assets) / ASSETS[method]
    if digest(file) != hashes[method]:
        raise ValueError('Encoder digest mismatch')
    weights = torch.load(file, map_location='cpu', weights_only=True)
    if method == 'frozen_resnet18':
        from torchvision.models import resnet18
        model = resnet18(weights=None)
        model.load_state_dict(weights, strict=True)
        model.fc = torch.nn.Identity()
    else:
        import timm
        from timm.models.vision_transformer import checkpoint_filter_fn
        model = timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=False,
                                  img_size=224, num_classes=0)
        weights = checkpoint_filter_fn(weights, model)
        model.load_state_dict(weights, strict=True)
    return model.requires_grad_(False).eval().cuda()


@torch.no_grad()
def transfer(model, image):
    """Fixed global display range in train-fold SDs, identical for both encoders."""
    mean = torch.tensor([.485, .456, .406], device='cuda')[None, :, None, None]
    sd = torch.tensor([.229, .224, .225], device='cuda')[None, :, None, None]
    out = []
    for part in torch.from_numpy(image).split(PROTOCOL['batch_size']):
        rgb = F.interpolate(part.cuda(), size=(224, 224), mode='bilinear', align_corners=False)
        rgb = (rgb.clamp(-3, 3) + 3.) / 6.
        out.append(model((rgb - mean) / sd).cpu().numpy())
    return np.vstack(out).astype(np.float64)


def blocks(batch):
    image, valid = batch['power'], batch['mask']
    side = PROTOCOL['grid_side']
    block = PROTOCOL['image_size'] // side
    shape = (len(image), side, block, side, block)
    n = valid.reshape(shape).sum((2, 4))
    sums = np.where(valid, image, 0).reshape(shape).sum((2, 4), dtype=np.float64)
    return np.divide(sums, n, out=np.full_like(sums, np.nan), where=n > 0).reshape(len(image), -1)


def inputs(batch, state, encoder_model=None, *, fit=False):
    """Use exactly the stored train transformations for all other partitions."""
    method, clinical = state['method'], state['modality'] == 'IC'
    if clinical:
        if fit:
            state['clinical'] = StandardScaler().fit(batch['c'])
        c = state['clinical'].transform(batch['c'])
    if method in DEEP or method in ASSETS:
        if fit:
            valid = batch['power'][batch['mask']].astype(np.float64)
            state['center'], state['spread'] = float(valid.mean()), float(valid.std())
            if not state['spread'] > 0:
                raise ValueError('Degenerate train image range')
        z = (batch['power'] - state['center']) / state['spread']
        image = np.where(batch['mask'], z, 0).astype(np.float32)[:, None]
        if method in DEEP:
            if not clinical:
                c = np.zeros((len(image), len(PROTOCOL['conditions'])))
            return np.concatenate([image, batch['mask'][:, None].astype(np.float32)], axis=1), c
        x = transfer(encoder_model, image)
    else:
        x = blocks(batch)
        if fit:
            seen = np.isfinite(x).sum(0)
            state['fill'] = np.divide(np.nansum(x, 0), seen, out=np.zeros(x.shape[1]), where=seen > 0)
        x = np.where(np.isfinite(x), x, state['fill'])
    if fit:
        state['pca'] = PCA(n_components=PROTOCOL['pca_dimensions'], svd_solver='full').fit(x)
    z = state['pca'].transform(x)
    if fit:
        state['scale'] = StandardScaler().fit(z)
    z = state['scale'].transform(z)
    return (np.column_stack((z, c)) if clinical else z,)
