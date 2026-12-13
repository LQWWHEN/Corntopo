"""Selection invariants on artificial rank patterns."""

import unittest

from select_anchors import DIRECTION, IMAGE, MAGNITUDE, MAXIMIZE, choose, rank_rows


def record(group, i, m, d):
    row = {k: (-v if k in MAXIMIZE else v) for keys, v in ((IMAGE, i), (MAGNITUDE, m), (DIRECTION, d))
           for k in keys}
    return dict(partition="validation", group_closed=True, selected_id=group, tier="formal", validation=row)


def fixture():
    data = {f"{k:03d}": dict(partition="validation", group_closed=True, selected_id=None,
                             tier=None, validation=None) for k in range(66, 101)}
    data["066"] = record("066_1", 2, 1, 2)
    data["067"] = record("067", 1, 3, 3)
    data["068"] = record("068", 3, 2, 1)
    data["069"] = record("069", 0, 0, 0)
    data["069"]["tier"] = "one_or_two_missed"
    return data


class TestAnchors(unittest.TestCase):
    def test_roles_and_tier(self):
        source = fixture()
        result = choose(source)
        self.assertEqual(result["selected"], {"joint": "066_1", "image": "067", "sia": "068"})
        self.assertNotIn("069", result["eligible"])
        source["068"] = source["070"]
        self.assertTrue(choose(source)["expanded_to_near"])
        self.assertEqual(choose(source)["selected"]["sia"], "069")

    def test_no_partial_or_test_input(self):
        data = fixture()
        del data["100"]
        with self.assertRaises(ValueError):
            choose(data)
        data = fixture()
        data["066"]["partition"] = "test"
        with self.assertRaises(ValueError):
            choose(data)
        data = fixture()
        data["066"]["test"] = {}
        with self.assertRaises(ValueError):
            choose(data)
        row = record("066", 1, 2, 3)["validation"]
        self.assertEqual(rank_rows({"a": row, "b": row})["a"]["joint"], 1.5)


if __name__ == "__main__":
    unittest.main()
