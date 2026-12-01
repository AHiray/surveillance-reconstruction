import unittest
import numpy as np
from oracle import metrics
from features import features
from panel import masks


class StudyTests(unittest.TestCase):
    def test_one_choice_for_whole_horizon(self):
        d = metrics(np.array([1.0, 1.0]), np.array([0.0, 4.0]), np.array([4.0, 0.0]))
        self.assertEqual(d["oracle"], 2.0)
        self.assertEqual(d["equal"], 1.0)
        self.assertEqual(d["tie"], 1.0)

    def test_mask_geometry_and_information(self):
        x = np.array([0.0, 1.0, np.nan, 3.0, 4.0, 8.0, 12.0])
        base = {
            c: np.array([0.0, np.nan, np.nan, 3.0, np.nan, 8.0, np.nan])
            for c in ["regular", "block", "random"]
        }
        v = {(c, j): a for c, j, a in masks(x, base, "tycho", "S", "1958-02-01")}
        for (c, j), z in v.items():
            if c != "native":
                self.assertEqual(np.isfinite(z).sum(), 3)
            self.assertTrue(np.isnan(z[np.isnan(x)]).all())
        near = v["near", 0]
        self.assertTrue(np.isnan(near[-1]))
        changed = x.copy()
        changed[~np.isfinite(near)] = 999
        np.testing.assert_equal(
            features(near, "tycho"),
            features(np.where(np.isfinite(near), changed, np.nan), "tycho"),
        )
        self.assertFalse(any(k.startswith("posthoc") for k in features(near, "tycho")))


if __name__ == "__main__":
    unittest.main()
