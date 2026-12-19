"""Synthetic checks of fold direction, tied counts and bilateral patient exclusion."""
import json
from pathlib import Path
import unittest

import numpy as np

from matched_consistency import direction_flags, exclude_patients, matched_contrasts, shared_counts
from module_uncertainty import summarize


class MatchedTest(unittest.TestCase):
    def test_fixed_pairs(self):
        root = Path(__file__).resolve().parent
        old, new = [json.loads((root/f).read_bytes()) for f in ('controls.json', 'supplement.json')]
        panel = matched_contrasts(old, new)
        self.assertEqual(len(panel), 33)
        self.assertEqual(panel['100_A29'][1], panel['100_A33'][1])
        self.assertNotEqual(panel['100_A33'][0], panel['100_A18'][0])
        new['shared_contrasts'].clear()
        with self.assertRaises(ValueError):
            matched_contrasts(old, new)

    def test_directions_and_ties(self):
        flags = direction_flags([[1, -.1, 1, 0], [1, -.2, 1, 0], [-3, .1, 1, 0]],
                                ['MAE', 'adjusted_accuracy', 'SIA_MAE', 'SSIM'])
        self.assertEqual(flags['majority'].tolist(), [False, True, True, False])
        self.assertEqual(flags['unanimous'].tolist(), [False, False, True, False])

    def test_linked_resampling(self):
        people = np.repeat(np.arange(32), 2)
        names = ['p', 'q', 'a', 'b']
        pairs = [(x, y) for x in range(32) for y in range(x)]
        wins = np.ones((len(pairs), 4))
        observations = np.ones((len(people), 4, 17))
        observations[people < 8, 2:, 1] = 2.
        controls = {'a': ('p', 'MAE'), 'b': ('q', 'MAE')}
        rows = exclude_patients([(people, observations, pairs, wins)] * 3, {1, 2})
        self.assertEqual(len(rows[0][0]), 60)
        self.assertEqual(len(rows[0][2]), 30*29//2)
        counted = shared_counts(rows, names, controls, draws=300)
        paired = summarize(rows, names, controls, draws=300)
        self.assertEqual(counted['patients'], 30)
        self.assertEqual(counted['results']['p']['shared_first'], 1.)
        self.assertEqual(counted['results']['q']['point'], 1)
        for c in controls:
            np.testing.assert_allclose(counted['adjusted'][c], paired['effects'][c]['primary_adjusted'],
                                       atol=1.e-12, rtol=0)


if __name__ == '__main__':
    unittest.main()
