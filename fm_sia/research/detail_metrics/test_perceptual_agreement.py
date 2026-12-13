"""Synthetic checks for direction, exact ties and strict baseline comparisons."""

import unittest

from perceptual_agreement import agreement


class TestAgreement(unittest.TestCase):
    def test_paired_and_unpaired_orderings(self):
        panel = {i: dict(lpips_alex=4-i, fid_2048=i, PSNR=i, SSIM=0.9, residual_skill=i,
                         highpass_rmse_D=4-i, adjusted_accuracy=0.5 if i < 3 else 0.8)
                 for i in (1, 2, 3)}
        result = agreement(panel, panel[2], {2, 3})
        lpips = result["lpips_alex"]
        self.assertEqual([lpips[k] for k in ("better", "overlap", "better_only", "joint_only")],
                         [1, 1, 0, 1])
        self.assertEqual(lpips["spearman"]["highpass_rmse_D"], 1)
        self.assertAlmostEqual(lpips["spearman"]["adjusted_accuracy"], 3**0.5 / 2)
        self.assertEqual(result["PSNR"], lpips)
        self.assertEqual(result["fid_2048"]["spearman"]["residual_skill"], -1)
        self.assertEqual(result["fid_2048"]["better_only"], 1)
        self.assertIsNone(result["SSIM"]["spearman"]["residual_skill"])
        self.assertEqual(result["SSIM"]["better"], 0)


if __name__ == "__main__":
    unittest.main()
