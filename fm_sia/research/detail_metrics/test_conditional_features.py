"""Synthetic geometry checks. No fitted model, records, or downloaded weights."""

import unittest

import numpy as np

from conditional_features import PairedChange, eligible_pairs


class TestContrast(unittest.TestCase):
    def test_swap_and_amplitude(self):
        pairs = eligible_pairs(["a", "b", "c", "c"], ["R", "R", "L", "L"])
        self.assertEqual(pairs.tolist(), [[0], [1]])
        p = np.array([[1., 0., 0.], [0., 0., 0.]])
        b = p[:, [1, 0, 2]]
        y = p[:, [2, 1, 0]]
        scorer = PairedChange(p, b, y, pairs)
        for a in (0., 0.5, 1., 1.5, -1.):
            got = scorer.score(a*y + 4*p - 3*b + 7)
            self.assertAlmostEqual(got['skill'], 2*a - a*a)
            self.assertAlmostEqual(got['rms_ratio'], abs(a))
            self.assertAlmostEqual(got['accuracy'], (1 + np.sign(a))/2)

    def test_constant_template_and_shared_offset(self):
        rng = np.random.default_rng(64)
        p, y, x = rng.normal(size=(3, 59, 4096))
        pairs = eligible_pairs(range(59), ["R"] * 30 + ["L"] * 29)
        template = 40 + rng.normal(size=(1, 4096))
        evaluator = PairedChange(p, p + template, y, pairs)
        fixed = evaluator.score(np.broadcast_to(template, x.shape))
        self.assertEqual(fixed['skill'], 0.)
        self.assertEqual(fixed['accuracy'], 0.5)
        self.assertEqual(fixed['rms_ratio'], 0.)
        shifted = PairedChange(p + template, p + 2*template, y + template, pairs)
        a, b = evaluator.score(x), shifted.score(x + template)
        for key in a:
            self.assertAlmostEqual(a[key], b[key], places=9)

    def test_equivalence_to_pairwise_projection(self):
        rng = np.random.default_rng(1801)
        p, b, y, x = rng.normal(size=(4, 8, 11))
        pairs = eligible_pairs(range(8), ["L"] * 4 + ["R"] * 4)
        for ref in (p + 0.3, b):
            scorer = PairedChange(p, ref, y, pairs)
            error = target = hits = 0.
            for i, j in pairs.T:
                u = np.stack([p[i]-p[j], ref[i]-ref[j]], axis=1)
                q = np.eye(p.shape[1]) - u @ np.linalg.pinv(u)
                a, z = q @ (x[i]-x[j]), q @ (y[i]-y[j])
                error += np.square(a-z).sum()
                target += np.square(z).sum()
                hits += int(a @ z > 0)
            got = scorer.score(x)
            self.assertAlmostEqual(got['skill'], 1-error/target)
            self.assertAlmostEqual(got['accuracy'], hits/len(pairs.T))
            self.assertEqual(scorer.score(p)['skill'], 0.)
            self.assertEqual(scorer.score(ref)['accuracy'], 0.5)
            self.assertAlmostEqual(scorer.score(y)['skill'], 1.)


if __name__ == "__main__":
    unittest.main()
