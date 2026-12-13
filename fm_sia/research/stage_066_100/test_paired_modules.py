"""Check signed effects and alignment on artificial summaries, without training."""
import unittest

from paired_modules import CLINICAL, IMAGE, INDIVIDUAL, compare


def sample(*values):
    return {"validation": dict(
        workbook_sha256="a", split_sha256="b", protocol={"steps": 1},
        fold_ids=[1, 2, 3], coverage=[[10, 60, 9, 7, 0, 0] for _ in range(3)],
        folds=[{key: value for key in IMAGE + INDIVIDUAL + CLINICAL} for value in values],
    )}


class PairedTest(unittest.TestCase):
    def test_full_improvement_and_ties(self):
        control = sample(2, 1, 0)
        control["validation"]["coverage"][2][4] = 1
        result = compare(sample(1, 1, 0), control, "validation")
        metrics = result["metrics"]
        self.assertEqual(len(metrics), 13)
        self.assertEqual(metrics["MAE"]["delta"], (1, 0, 0))
        self.assertEqual(metrics["MAE"]["full_better"], 1)
        self.assertEqual(metrics["MAE"]["ties"], 2)
        self.assertEqual(metrics["adjusted_accuracy"]["control_better"], 1)
        self.assertAlmostEqual(metrics["PSNR"]["sd"], 2 ** 0.5 / 3)
        self.assertEqual(result["undefined_axis"][-1], ((0, 0), (1, 0)))

    def test_reject_unpaired_inputs(self):
        for key, value in (("fold_ids", [2, 1, 3]), ("split_sha256", "c"), ("protocol", {"steps": 4}),
                           ("coverage", [[10, 59, 9, 7, 0, 0]] * 3)):
            control = sample(1, 1, 0)
            control["validation"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(sample(1, 1, 0), control, "validation")


if __name__ == "__main__":
    unittest.main()
