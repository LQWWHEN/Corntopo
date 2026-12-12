"""Fold isolation, ring controls and maintenance entry points for the three-field flow."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cddpm'))
import train
from model.tomography import CHANNELS, RINGS, encode_fields, fit_tomography
from predict import load_checkpoint, predict_case


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def prepared(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(81)
    root = tmp_path/'data'
    fields = tmp_path/'preop_aux_v1'
    fields.mkdir()
    front = root/'raw/FRONT'
    front.mkdir(parents=True)
    book, split = root/'book', root/'split'
    book.write_bytes(b'workbook')
    split.write_bytes(b'split')
    y, x = np.mgrid[-70:71, -70:71]
    valid = x**2 + y**2 < 48**2
    hashes = {}
    for label in (1, 2):
        arr = np.stack([.15 + x*.0001, 550 + .4*y]) if label == 1 else np.full((2,141,141),7000.)
        path = fields/f'{label}_pre.npy'
        np.save(path, arr*valid)
        hashes[path.name] = digest(path)
    meta = dict(schema='preop_aux_v1', channels=CHANNELS, missing=0, workbook=digest(book),
                split=digest(split), sha256=hashes)
    (fields/'manifest.json').write_text(json.dumps(meta))
    for phase, change in [('pre',0.), ('post',.2)]:
        np.save(front/f'1_{phase}.npy', 44 + .01*x + change)
    args = train.get_args(['--model','fm_sia','--data_root',str(root),'--excel_path',str(book),
                           '--split_file',str(split),'--conditions','pre_age_years','--sia_prediction','polar_direct',
                           '--image_backbone','power_change_fno','--mean_change_reference','--fusion_method','film',
                           '--tomography','full','--lambda_sia','1','--sample_steps','2','--eval_samples','1',
                           '--fno_modes','6','6','--fno_hidden_channels','8','--fno_layers','2','--device','cpu'])
    stats = dict(tomography=fit_tomography(args,[1]), clinical=dict(mean=[50.],std=[10.]),
                 image=dict(minimum=40., scale=10., mean_change=np.full((128,128),.01).tolist()),
                 sia=dict(mean=[.2,.3], std=[.5,.6], polar_median_magnitude=.5, polar_initial_phase=.4))
    return args, stats, fields/'1_pre.npy', front/'1_pre.npy'


def test_training_only_scaling_and_direction_ablation(prepared):
    args, stats, path, _ = prepared
    scale = stats['tomography']
    np.testing.assert_allclose(scale['mean'], [.15,550.], atol=1e-10)
    mask = np.ones((128,128), bool)
    mask[64,64] = False
    full, rings, support = [encode_fields(path,scale,mode,mask) for mode in ('full','rings','support')]
    assert RINGS[64,64] == 0 and RINGS[64,69] == 1 and RINGS[68,67] == 1
    assert full[1,64,70] > 0 and full[2,70,64] > 0
    torch.testing.assert_close(support[0], full[0])
    torch.testing.assert_close(rings[0], full[0])
    assert not support[1:].any() and not full[:,64,64].any() and not full[:,0,0].any()
    # A pure linear ramp on a centred disk has zero ring mean.
    assert rings[1:].abs().max() < 1e-5
    np.save(path, np.ones((2,141,141)))
    with pytest.raises(ValueError, match='inventory'):
        fit_tomography(args,[1])


def test_joint_update_and_reload(prepared, tmp_path):
    args, stats, path, front = prepared
    df = pd.DataFrame([dict(label_index=1, pre_age_years=60., delta_front_X=.4, delta_front_Y=.2)])
    batch = torch.utils.data.default_collate([train.make_dataset(args,df,[1],stats,training=True)[0]])
    model = train.build_model(args,stats)
    cpu = torch.device('cpu')
    optimizer = torch.optim.AdamW(model.parameters(),lr=args.lr)
    balancer = train.build_task_balancer(args,model,cpu)
    scores = train.train_one_epoch(model,[batch],optimizer,cpu,balancer=balancer)
    assert np.isfinite(scores['loss'])
    lift = model.condition_encoder.in_conv
    for layer in (lift.shape, lift.curvature, lift.thickness, lift.mix):
        assert optimizer.state[layer.weight]['exp_avg'].abs().sum() > 0
    model.eval()
    point = train.sample_batch(model,batch,args,cpu)
    # Neither postoperative values nor their support participate in the prediction.
    alternate = dict(batch,target=torch.full_like(batch['target'],float('nan')),
                     mask_post=torch.zeros_like(batch['mask_post']))
    alt = train.sample_batch(model,alternate,args,cpu)
    for key in ('pred','sia','sia_vector'):
        torch.testing.assert_close(point[key],alt[key])
    checkpoint = tmp_path/'selected.pth'
    try:
        torch.save(dict(pipeline_version=train.PIPELINE_VERSION,config=train.run_config(args),
                        model=model.state_dict(),stats=stats,ema=None),checkpoint)
        restored, config, saved, _ = load_checkpoint(checkpoint,'cpu',cpu_threads=1)
    finally:
        checkpoint.unlink(missing_ok=True)
    _, arrays = predict_case(restored,config,saved,cpu,front,[60.],tomography_path=path)
    np.testing.assert_allclose(arrays['post_prediction_raw'],point['pred'][0,0].numpy()*10 + 40,atol=2e-5)
    np.testing.assert_allclose(arrays['sia_vector_samples'][0],point['sia_vector'][0].numpy(),atol=2e-5)
