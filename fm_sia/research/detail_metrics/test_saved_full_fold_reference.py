import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

import score_saved_validation as score


class SavedFullFoldReferenceTest(unittest.TestCase):
    def test_original_template_is_scored_without_fitting(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tmp_path = Path(tmp.name)
        train, test = (tmp_path / name for name in ('train', 'test'))
        scale = 4.
        pre = np.full((16, 16), 42., dtype=np.float32)
        target = pre + 1.5
        valid = np.ones_like(pre, dtype=bool)
        normalization = dict(scale=scale, minimum=40., mean_change=np.full_like(pre, .25).tolist())
        for root in (train, test):
            folder = root / 'fold_01'
            folder.mkdir(parents=True)
            (folder / 'normalization.json').write_text(json.dumps({'image':normalization}))
        (train / 'config.json').write_text('{"mean_change_reference":true}')
        receipt = dict(status='PASS',partition='test',frozen_split_sha256='synthetic-split',
                       train_config_sha256=score.digest(train / 'config.json'))
        (test / 'selected_test_receipt.json').write_text(json.dumps(receipt))
        destination = test / 'fold_01/test_results'
        destination.mkdir()
        accumulator = score.MetricAccumulator()
        accumulator.update(score.normalized_tensor(pre + 1., valid, normalization),
                           score.normalized_tensor(target, valid, normalization), torch.from_numpy(valid)[None, None])
        (destination / 'best.json').write_text(json.dumps(accumulator.compute()))
        fold = dict(fold=1, train=['training-eye'], test=['held-out-eye'])
        args = SimpleNamespace(image_size=16, center_split_patients=None)
        with ExitStack() as patches:
            patches.enter_context(patch.object(score, 'load_inputs', return_value=(
                {'mean_change_reference':True}, args, [fold], {'split_sha256':'synthetic-split'})))
            patches.enter_context(patch.object(score, 'pairs_for_fold', return_value=[(pre + 1., pre, target, valid, valid)]))
            patches.enter_context(patch.object(score, 'fit_mean_power_change', side_effect=AssertionError('Test tried to fit a reference')))
            result = score.evaluate(None, None, test, 'test', train)
            self.assertTrue(result['folds'][0]['saved_reference_verified'])
            self.assertEqual(result['aggregates']['reference_sse_D2']['mean'], 16 * 16 * .5**2)
            self.assertEqual(result['aggregates']['residual_skill']['mean'], 0.)
            normalization['mean_change'][0][0] = 0.
            (test / 'fold_01/normalization.json').write_text(json.dumps({'image':normalization}))
            with self.assertRaisesRegex(ValueError, 'differs from the original training fold'):
                score.evaluate(None, None, test, 'test', train)


if __name__ == '__main__':
    unittest.main()
