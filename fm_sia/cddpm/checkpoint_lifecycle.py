"""Remove a completed experiment's temporary weights after an audited decision."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

NAMES = {'best.pth','final.pth','last.pth','best_image.pth','best_sia.pth'}
NAMES |= {name+suffix for name in tuple(NAMES) for suffix in ('.tmp','.linktmp')}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def require_metric(metrics, key):
    value = metrics.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'Selected test metric is missing or non-finite: {key}')


def prediction_artifacts_sha256(folder, cases, includes_sia):
    digest = hashlib.sha256()
    for index in range(cases):
        for suffix in ('pred_raw.npy', 'sia_samples.npz') if includes_sia else ('pred_raw.npy',):
            name = f'{index:06d}_{suffix}'
            digest.update(name.encode('ascii'))
            digest.update(bytes.fromhex(sha256(folder/name)))
    return digest.hexdigest()


def verify_test_metrics(metrics, config, size):
    for key in ('PSNR', 'SSIM', 'RMSE', 'MAE'):
        require_metric(metrics, key)
        if key+'_valid' in metrics and metrics[key+'_valid'] != metrics[key]:
            raise ValueError('Selected test metric aliases disagree with the valid domain')
    if config['model'] != 'fm_sia':
        return
    for key in ('SIA_MAE', 'SIA_RMSE'):
        require_metric(metrics, key)
    if config.get('sia_mode', 'vector') == 'scalar':
        return
    require_metric(metrics, 'Vector_RMSE')
    for suffix in ('nonzero', 'ge_0p1D'):
        name = f'Axis_{suffix}'
        count, undefined = metrics.get(f'{name}_GT_count'), metrics.get(f'{name}_undefined_pred_count')
        if (type(count) is not int or not 0 <= count <= size or type(undefined) is not int
                or not 0 <= undefined <= count):
            raise ValueError('Selected test axis counts differ from the scored cohort')
        require_metric(metrics, f'{name}_coverage')
        if not math.isclose(metrics[f'{name}_coverage'], count / size, abs_tol=1e-12):
            raise ValueError('Selected test axis coverage differs from the scored cohort')
        for key, applicable in [('MAE_deg', count), ('RMSE_deg', count), ('defined_MAE_deg', count - undefined)]:
            full_key = f'{name}_{key}'
            if applicable:
                require_metric(metrics, full_key)
            elif full_key not in metrics or metrics[full_key] is not None:
                raise ValueError('Undefined selected test axis metric must be recorded as null')


def verify_selected_test(run, tested, validation, test, audit, audit_record, cleanup_path):
    config_path = run/'config.json'
    config = read(config_path)
    split_path = Path(config['split_file'])
    receipt_path = tested/'selected_test_receipt.json'
    verification_path = tested/'saved_validation_verification.json'
    receipt, verification = read(receipt_path), read(verification_path)
    identities = dict(test_summary_sha256=sha256(tested/'cv_summary.json'),
                      validation_verification_sha256=sha256(verification_path),
                      train_config_sha256=sha256(config_path), frozen_split_sha256=sha256(split_path))
    binding = dict(audit_sha256=sha256(audit_record), selected_test_receipt_sha256=sha256(receipt_path), **identities)
    previous = read(cleanup_path) if cleanup_path.is_file() else {}
    can_resume = (previous.get('status') in ('cleanup_pending', 'PASS') and
                  previous.get('verified_selected_test') == binding and previous.get('outcome') == 'tested')
    if (test.get('test_mode') != 'selected_only' or validation['reporting_partition'] != 'val'
            or test['requested_folds'] != 3 or test['completed_folds'] != 3
            or validation['completed_folds'] != 3 or config['best_metric'] != 'MAE'):
        raise ValueError('Selected test requires all three validation-MAE-selected folds')
    if receipt.get('schema') != 'selected_best_test_v1' or (receipt.get('status'), receipt.get('partition')) != ('PASS', 'test'):
        raise ValueError('Selected test completion receipt did not pass')
    if verification.get('schema') != 'selected_best_validation_v1' or (verification.get('status'), verification.get('partition')) != ('PASS', 'val'):
        raise ValueError('Selected validation readback receipt did not pass')
    if any(receipt.get(key) != value for key, value in identities.items()):
        raise ValueError('Selected test completion receipt differs from the archived outcomes')
    if any(verification.get(key) != identities[key] for key in ('train_config_sha256', 'frozen_split_sha256')):
        raise ValueError('Validation readback receipt differs from the selected training configuration')
    if (audit.get('schema') != 'post065_selected_test_audit_v1' or audit.get('test_partition') != 'test'
            or audit.get('verified_folds') != [1, 2, 3]
            or any(audit.get(key) != value for key, value in identities.items())
            or audit.get('selected_test_receipt_sha256') != binding['selected_test_receipt_sha256']
            or audit.get('training_seconds') != 0 or read(tested/'phase_timing.json')['training_seconds'] != 0):
        raise ValueError('Independent audit is missing or does not identify this validated frozen test')
    if set(test.get('aggregate', {})) != {'best'}:
        raise ValueError('Selected test summary must contain only image-selected aggregate scores')
    folds = read(split_path)['folds'][:3]
    for split, train_row, test_row, verified, completed, checked in zip(
            folds, validation['fold_results'], test['fold_results'], verification['checkpoints'],
            receipt['checkpoints'], audit['folds'], strict=True):
        number = split['fold']
        if {obj['fold'] for obj in (train_row, test_row, verified, completed, checked)} != {number}:
            raise ValueError('Selected test and validation readback fold orders differ')
        if 'final' in test_row or test_row['sizes'] != train_row['sizes'] or test_row['sizes']['test'] != len(split['test']):
            raise ValueError('Selected test fold contains an unexpected selection or partition size')
        fold_folder = run/f'fold_{number:02d}'
        test_folder = tested/fold_folder.name
        checkpoint = fold_folder/'best_image.pth'
        selected_path = test_folder/'best_selection.json'
        selected = read(selected_path)
        training_metrics = fold_folder/'validation_results/best.json'
        required = {'fold', 'name', 'epoch', 'checkpoint_file', 'checkpoint_sha256',
                    'validation_metrics_sha256', 'validation_metrics_compared'}
        if (not required <= verified.keys()
                or selected != read(fold_folder/'best_selection.json')
                or selected != {'epoch': verified['epoch'], 'metric': 'MAE', 'persisted': True}
                or (verified['name'], verified['checkpoint_file'], completed['epoch']) != ('best', 'best_image.pth', verified['epoch'])
                or verified['checkpoint_sha256'] != completed['checkpoint_sha256']
                or verified['validation_metrics_sha256'] != sha256(training_metrics)
                or verified['validation_metrics_compared'] != len(read(training_metrics))):
            raise ValueError('Selected test does not match its frozen validation checkpoint')
        if checkpoint.exists():
            if sha256(checkpoint) != verified['checkpoint_sha256']:
                raise ValueError('Selected image checkpoint no longer matches its validated hash')
        elif not can_resume:
            raise ValueError('Selected image checkpoint is missing before verified cleanup')
        scores_path = test_folder/'test_results/best.json'
        predictions = scores_path.parent/'best'
        if (completed['test_metrics_sha256'] != sha256(scores_path)
                or completed['predictions_csv_sha256'] != sha256(predictions/'predictions.csv')
                or completed['evaluation_sha256'] != sha256(predictions/'evaluation.json')
                or completed['selection_sha256'] != sha256(selected_path)):
            raise ValueError('Selected test artifacts changed after completion')
        metrics = read(scores_path)
        if metrics != test_row['best'] or metrics != read(predictions/'metrics.json') or metrics != checked['metrics']:
            raise ValueError('Selected test metrics differ among fold records')
        if (checked['checkpoint_sha256'] != completed['checkpoint_sha256']
                or checked['selected_epoch'] != completed['epoch']
                or checked['prediction_artifacts_sha256'] != prediction_artifacts_sha256(
                    predictions, len(split['test']), includes_sia=config['model'] == 'fm_sia')):
            raise ValueError('Selected test prediction files differ from the independently audited artifacts')
        evaluated = read(predictions/'evaluation.json')
        if (evaluated.get('partition') != 'test' or evaluated.get('samples') != len(split['test'])
                or evaluated.get('valid_pixels', 0) <= 0):
            raise ValueError('Selected test evaluation does not describe a scored test fold')
        verify_test_metrics(metrics, config, len(split['test']))
    return binding, previous if can_resume else {}


def finalize_checkpoints(run_dir, audit_record, outcome, test_dir=None):
    run = Path(run_dir).resolve(strict=True)
    audit = read(audit_record); summary = read(run/'cv_summary.json')
    destination = run/'checkpoint_cleanup.json'
    binding, previous = None, {}
    if audit.get('audit', audit.get('status')) != 'PASS':
        raise ValueError('Result audit must pass before checkpoint cleanup')
    if summary['completed_folds'] != summary['requested_folds']:
        raise ValueError('Training is incomplete')
    if outcome == 'rejected':
        if summary['reporting_partition'] != 'val' or audit.get('selected_for_frozen_test') is not False:
            raise ValueError('Expected an audited validation rejection')
    elif outcome == 'tested':
        tested = Path(test_dir).resolve(strict=True) if test_dir else run
        test = read(tested/'cv_summary.json')
        if (test['reporting_partition'] != 'test' or test['completed_folds'] != summary['completed_folds']
                or [f['fold'] for f in test['fold_results']] != [f['fold'] for f in summary['fold_results']]):
            raise ValueError('Test folds are incomplete or differ')
        if test.get('test_mode') == 'selected_only' or (tested/'selected_test_receipt.json').exists():
            binding, previous = verify_selected_test(run, tested, summary, test, audit, audit_record, destination)
        else:
            for fold in test['fold_results']:
                for name in ('best','final'):
                    metrics = read(tested/f"fold_{fold['fold']:02d}"/'test_results'/f'{name}.json')
                    if metrics != fold[name] or not {'PSNR','SSIM','RMSE'} <= metrics.keys():
                        raise ValueError('Test metrics are missing or inconsistent')
    else:
        raise ValueError('Outcome must be tested or rejected')
    paths = []
    for fold in summary['fold_results']:
        folder = run/f"fold_{fold['fold']:02d}"
        if folder.is_symlink() or folder.resolve().parent != run:
            raise ValueError('Checkpoint folder must be inside this run')
        for path in folder.iterdir():
            if path.name in NAMES:
                if path.is_symlink() or not path.is_file():
                    raise ValueError('Expected a regular experiment checkpoint')
                paths.append(path)
    if binding is not None:
        remaining = [p for p in run.rglob('*') if p.is_file() and
                     (p.suffix in ('.pt','.pth','.ckpt','.safetensors') or p.name in NAMES) and p not in paths]
        if remaining:
            raise ValueError('Unrecognized checkpoint residue requires review before cleanup')
        if previous.get('status') == 'PASS' and not paths:
            return previous
    files = {row['path']: row for row in previous.get('files', ())}
    files.update((str(p.relative_to(run)), dict(path=str(p.relative_to(run)), bytes=p.stat().st_size)) for p in paths)
    receipt = dict(outcome=outcome, status='cleanup_pending', files=list(files.values()),
        note='Sizes are logical; checkpoint hardlinks may share storage')
    if binding is not None:
        receipt['verified_selected_test'] = binding
    destination.write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    for path in paths: path.unlink()
    residue = [str(p.relative_to(run)) for p in run.rglob('*')
               if p.is_file() and (p.suffix in ('.pt','.pth','.ckpt','.safetensors') or p.name in NAMES)]
    if residue:
        raise ValueError(f'Unrecognized checkpoint residue requires review: {residue}')
    receipt.update(status='PASS', remaining_checkpoints=0,
                   completed_utc=datetime.now(timezone.utc).isoformat())
    destination.write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run_dir',required=True);p.add_argument('--audit_record',required=True)
    p.add_argument('--outcome',choices=['tested','rejected'],required=True)
    p.add_argument('--test_dir');a=p.parse_args()
    print(json.dumps(finalize_checkpoints(a.run_dir,a.audit_record,a.outcome,a.test_dir),indent=2))


if __name__ == '__main__': main()
