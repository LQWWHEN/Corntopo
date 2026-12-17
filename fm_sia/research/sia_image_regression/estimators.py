"""Fixed analytic and neural polar regressors on a common full-cylinder target."""
import random

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
import torch
from torch import nn
from torch.utils.data import DataLoader

from cohort import PROTOCOL as P, SEED, score, targets, vector
from features import DEEP, inputs

NEURAL = (*DEEP, 'tabm')


def seed_fold(fold):
    seed = SEED + fold
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    return seed


def regressor(method, seed):
    if method == 'svr':
        return SVR(kernel='rbf', gamma='scale', C=1., epsilon=.1)
    if method == 'forest':
        return RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                     max_features=1., n_jobs=1, random_state=seed)
    return Ridge(alpha=47.)


class Direct(nn.Module):
    def __init__(self, method):
        super().__init__()
        import timm
        name = 'swin_tiny_patch4_window7_224' if method == 'swin_tiny' else method
        opts = dict(img_size=P['image_size'], window_size=4) if method == 'swin_tiny' else {}
        self.feature = timm.create_model(name, in_chans=2, num_classes=0, pretrained=False,
                                         drop_path_rate=0., **opts)
        self.visual = nn.Sequential(nn.LayerNorm(self.feature.num_features),
                                    nn.Linear(self.feature.num_features, 64), nn.GELU())
        self.readout = nn.Sequential(nn.Linear(64 + len(P['conditions']), 32), nn.GELU(),
                                     nn.Linear(32, 3))

    def forward(self, image, clinical):
        z = self.visual(self.feature(image))
        return self.readout(torch.cat((z, clinical), dim=1))[:, None, :]


def network(state):
    if state['method'] == 'tabm':
        from tabm import TabM
        from rtdl_num_embeddings import PiecewiseLinearEmbeddings
        bins = state['bins']
        return TabM.make(n_num_features=len(bins), d_out=3,
                         num_embeddings=PiecewiseLinearEmbeddings(
                             bins, 8, activation=False, version='B'),
                         n_blocks=2, d_block=64, k=8, dropout=.1)
    return Direct(state['method'])


def tensors(x):
    return tuple(torch.tensor(a, dtype=torch.float32, device='cuda') for a in x)


@torch.no_grad()
def forward(model, x):
    model.eval()
    chunks = [model(*(v[j:j + P['batch_size']] for v in x)).mean(1)
              for j in range(0, len(x[0]), P['batch_size'])]
    return vector(torch.cat(chunks).cpu().numpy())


def classical(models, x):
    return vector(np.column_stack([m.predict(x[0]) for m in models]))


def fit(method, modality, train, valid, fold, encoder_model, progress):
    seed = seed_fold(fold)
    state = dict(method=method, modality=modality, fold=fold)
    x = inputs(train, state, encoder_model, fit=True)
    val = inputs(valid, state, encoder_model)
    y, stable = targets(train['q'])
    if method not in NEURAL:
        state['models'] = [regressor(method, seed).fit(x[0][use], y[use, j])
                           for j, use in enumerate([slice(None), stable, stable])]
        pred = classical(state['models'], val)
        metrics = score(pred, valid['q'])
        return state, pred, [dict(epoch=0, metrics=metrics)], 0
    if method == 'tabm':
        from rtdl_num_embeddings import compute_bins
        state['bins'] = compute_bins(torch.tensor(x[0], dtype=torch.float32), 8)
    model = network(state).cuda()
    state['parameter_count'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=P['learning_rate'],
                                  weight_decay=P['weight_decay'])
    loader = DataLoader(range(len(y)), shuffle=True, batch_size=P['batch_size'],
                        generator=torch.Generator().manual_seed(seed))
    x, val = tensors(x), tensors(val)
    y, stable = tensors((y, stable))
    best, history = np.inf, []
    for epoch in range(1, P['epochs'] + 1):
        model.train()
        for i in loader:
            i = i.cuda()
            outputs = model(*(v[i] for v in x))
            error = (outputs - y[i, None, :]).square()
            use = stable[i]
            loss = error[..., 0].mean() + (error[..., 1:].mean((1, 2)) * use).sum() / use.sum().clamp_min(1.)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        if epoch == 1 or epoch % P['eval_every'] == 0 or epoch == P['epochs']:
            pred = forward(model, val)
            metrics = score(pred, valid['q'])
            history.append(dict(epoch=epoch, metrics=metrics))
            if metrics[P['checkpoint_key']] < best:
                best = metrics[P['checkpoint_key']]
                best_epoch, best_prediction = epoch, pred
                state['weights'] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            progress(epoch)
    return state, best_prediction, history, best_epoch


def infer(state, batch, encoder_model):
    x = inputs(batch, state, encoder_model)
    if state['method'] not in NEURAL:
        return classical(state['models'], x)
    model = network(state)
    model.load_state_dict(state['weights'], strict=True)
    return forward(model.cuda(), tensors(x))
