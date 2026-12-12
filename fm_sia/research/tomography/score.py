"""Patient-paired comparison of the complete, ring-averaged and support-only preoperative fields."""
import argparse
import json
from pathlib import Path
import sys

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / 'transport_endpoint'))
from score_paired_endpoints import digest, evaluate, read

ARMS = ('full', 'rings', 'support')


def matching_recipe(configs):
    common = None
    for arm, cfg in configs.items():
        required = dict(tomography=arm, model='fm_sia', image_backbone='power_change_fno',
                        k_folds=3, epochs=200, image_size=128, eye_frame='native', augmentation='none',
                        best_metric='MAE', mean_change_reference=True, use_ema=False, save_checkpoints=True,
                        save_predictions=True, eval_samples=1, sample_steps=100, reconstruction_domain='valid',
                        image_loss_units='normalized', fno_layers=4, fno_hidden_channels=64, fno_modes=[32,32],
                        fno_domain_padding=.05, lambda_sia=1., lr=.0001, seed=42, eval_seed=2026, batch_size=8,
                        sia_prediction='polar_direct', fusion_method='film', strict_determinism=True,
                        conditions=['pre_age_years','pre_GENERAL DATA_Cornea Front Astig',
                                    'pre_GENERAL DATA_K Max (Front)','pre_GENERAL DATA_Pachy Min'])
        if any(cfg.get(k) != v for k,v in required.items()):
            raise ValueError(f'{arm} differs from the registered initial configuration')
        recipe = {k:v for k,v in cfg.items() if k not in ('save_dir','tomography')}
        if common is not None and common != recipe:
            raise ValueError('The three training recipes differ beyond the preoperative field intervention')
        common = recipe


def main():
    import torch
    from threadpoolctl import threadpool_limits
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--partition',choices=('validation','test'),required=True)
    for name in (*ARMS, 'split-file', 'data-root', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    runs = {arm:getattr(args,arm) for arm in ARMS}
    for fold in (1,2,3):
        norms = [read(run/f'fold_{fold:02d}/normalization.json') for run in runs.values()]
        if 'tomography' not in norms[0] or not all(n == norms[0] for n in norms):
            raise ValueError('Expected the same training-only normalization for every arm')
    with threadpool_limits(limits=1):
        report = evaluate(runs,args.partition,args.split_file,args.data_root,arms=ARMS,check_recipe=matching_recipe)
    report['design_sha256'] = digest(Path(__file__))
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    main()
