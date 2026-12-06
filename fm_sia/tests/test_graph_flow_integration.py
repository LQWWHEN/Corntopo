"""Synthetic normal-path fit, validation selection and point readback for graph flow."""

import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cddpm'))
from case_context import CASE_FIELDS
from model.graph_flow_geometry import complete_window_ids
from predict import load_checkpoint, predict_case
import train


def test_graph_two_arm_maintenance_entry(tmp_path):
    torch.set_num_threads(1)
    raw = tmp_path / 'raw/FRONT'
    raw.mkdir(parents=True)
    yy, xx = np.indices((22,22),dtype=np.float32)
    rows = []
    for label, change in enumerate((1.3,.8,.6)):
        pre = np.full((128,128),np.nan,dtype=np.float32)
        pre[53:75,53:75] = 41. + .014 * yy + .023 * xx + .15 * label
        pre[61:64,64:66] = np.nan
        post = pre + change
        post[55:58,62:65] = np.nan
        np.save(raw/f'{label}_pre.npy',pre)
        np.save(raw/f'{label}_post.npy',post)
        clinical = dict(zip(CASE_FIELDS,(40.+label,1.+.1*label,43.+label,530.+label),strict=True))
        rows.append(dict(label_index=label,delta_front_X=.25+.19*label,delta_front_Y=-.6+.1*label,**clinical))
    table, fold = pd.DataFrame(rows),dict(fold=1,train=[0,1],val=[2],test=[])
    base = ['--excel_path','unused','--data_root',str(tmp_path),'--conditions',*CASE_FIELDS,
            '--mean_change_reference','--fusion_method','film','--image_loss_units','diopter',
            '--eval_samples','4','--sample_steps','16','--lambda_sia','1','--num_workers','0','--cpu_threads','1',
            '--batch_size','2','--validation_only','--save_predictions','--save_checkpoints','--strict_determinism']
    old = train.get_args(['--excel_path','unused','--data_root',str(tmp_path)])
    assert old.image_backbone == 'unet' and old.graph_flow_endpoint == 'none'
    assert train.saved_config_value({},'graph_flow_endpoint') == 'none'
    assert 'graph_flow_endpoint' not in train.run_config(old)
    configs = [train.get_args(base+['--graph_flow_endpoint',kind]) for kind in ('geodesic','flat')]
    assert all(a.epochs == 200 and a.image_backbone == 'graph_flow' for a in configs)
    assert {k for k in vars(configs[0]) if getattr(configs[0],k) != getattr(configs[1],k)} == {'graph_flow_endpoint'}
    with pytest.raises(ValueError,match='Graph flow requires'):
        train.get_args(base+['--graph_flow_endpoint','flat','--eval_samples','1'])

    device = torch.device('cpu')
    receipts = {}
    norm_reference = None
    for kind in ('geodesic','flat'):
        args = train.get_args(base+['--graph_flow_endpoint',kind,'--epochs','1','--save_dir',str(tmp_path/kind)])
        folder = Path(args.save_dir)/'fold_01'
        started = perf_counter()
        try:
            result = train.run_fold(args,table,fold,device)
            fold_seconds = perf_counter()-started
            train_loss = json.loads((folder/'history.json').read_bytes())[0]['train']
            assert train_loss['loss_image'] > 0 and train_loss['loss_sia'] > 0
            assert json.loads((folder/'best_selection.json').read_bytes()) == {'epoch':1,'metric':'MAE','persisted':True}
            model, loaded, stats, _ = load_checkpoint(folder/'best_image.pth','cpu',cpu_threads=1)
            assert loaded.graph_flow_endpoint == model.graph_kind == kind
            assert train.build_task_balancer(loaded,model,device) is None
            assert torch.count_nonzero(model.velocity_head.weight) or torch.count_nonzero(model.velocity_head.bias)
            assert torch.count_nonzero(model.sia_head.bias)
            if norm_reference is None:
                norm_reference = stats['image']
            else:
                assert stats['image'] == norm_reference
            known = np.isfinite(np.load(raw/'0_pre.npy'))
            common = known & np.isfinite(np.load(raw/'0_post.npy'))
            all_windows, supervised = complete_window_ids(known,known),complete_window_ids(known,common)
            assert 0 < len(supervised) < len(all_windows)

            train_data = train.make_dataset(loaded,table,[0],stats,training=True)
            batch = next(iter(train.make_loader(train_data,loaded,device)))
            model.zero_grad(set_to_none=True)
            loss = train.forward_batch(model,batch,device)
            loss['loss'].backward()
            assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            assert model.velocity_head.weight.grad.abs().sum() > 0 and model.sia_head.bias.grad.abs().sum() > 0
            empty = {**batch,'mask_post':torch.zeros_like(batch['mask_post'])}
            empty_loss = train.forward_batch(model,empty,device)
            torch.testing.assert_close(empty_loss['loss_image'],torch.zeros(()))
            torch.testing.assert_close(empty_loss['loss_sia'],loss['loss_sia'])

            sources = [model.evaluation_source([2,3],loaded.eval_seed,index) for index in range(4)]
            assert all(x.shape == (2,2,128,128) for x in sources)
            assert all(not torch.equal(sources[0],x) for x in sources[1:])
            reordered = model.evaluation_source([3,2],loaded.eval_seed,0)
            torch.testing.assert_close(sources[0],reordered.flip(0),rtol=0,atol=0)
            val_data = train.make_dataset(loaded,table,[2],stats)
            batch = next(iter(train.make_loader(val_data,loaded,device)))
            bare = {key:batch[key] for key in ('input','condition','mask_pre','label')}
            trajectories = []
            sample_many = model.sample_many

            def capture_trajectories(*args):
                members = sample_many(*args)
                trajectories.extend(member['pred'] for member in members)
                return members

            with patch.object(model,'sample_many',capture_trajectories):
                start = perf_counter()
                out = train.sample_batch(model,bare,loaded,device)
                sample_seconds = perf_counter()-start
            assert len(trajectories) == 4 and any(not torch.equal(trajectories[0],x) for x in trajectories[1:])
            torch.testing.assert_close(out['pred'],torch.stack(trajectories).mean(0),rtol=0,atol=0)
            assert torch.count_nonzero(out['sia_sample_std']) == 0
            assert torch.equal(out['sia_vector_samples'],out['sia_vector'][None].expand(4,-1,-1))
            raw_archived = folder/'validation_results/best/000000_pred_raw.npy'
            record, arrays = predict_case(model,loaded,stats,device,raw/'2_pre.npy',table.loc[2,CASE_FIELDS].tolist(),sample_id=2)
            np.testing.assert_allclose(arrays['post_prediction_raw'],np.load(raw_archived),rtol=0,atol=1e-6,equal_nan=True)
            np.testing.assert_allclose([record['pred_delta_X'],record['pred_delta_Y']],out['sia_vector'][0].numpy())
            saved = json.loads((raw_archived.parent/'evaluation.json').read_bytes())
            assert (saved['graph_flow_endpoint'],saved['eval_samples'],saved['point_ode_steps']) == (kind,4,16)
            assert saved['sia_sample_semantics'] == record['sia_sample_semantics'] == 'repeated physical point vector'
            assert record['pred_axis_deg'] is not None and not record['sample_std_is_calibrated_uncertainty']
            receipts[kind] = dict(parameters=sum(p.numel() for p in model.parameters()),fold_wall_seconds=fold_seconds,
                                  synthetic_training_seconds=result['timing']['train_seconds'],single_eye_seconds=sample_seconds,
                                  full_observed_windows=len(all_windows),posterior_observed_windows=len(supervised))
        finally:
            for path in folder.glob('*.pth*'):
                path.unlink()
    assert not list(tmp_path.rglob('*.pth*'))
    assert receipts['geodesic']['parameters'] == receipts['flat']['parameters']
    print('GRAPH_FLOW_SYNTHETIC '+json.dumps(dict(status='PASS', checkpoint_files_remaining=0, arms=receipts)))
