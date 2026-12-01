import unittest
import numpy as np
from tail import features, trend_features


class TailFeaturesTest(unittest.TestCase):
    def test_only_trailing_values_can_change(self):
        x = np.array([np.nan, 2.0, np.nan, 4.0, 8.0, np.nan, np.nan])
        old, last, age, scale = features(x, "grid_gru")
        new, last2, age2, scale2 = trend_features(x, "grid_gru")
        np.testing.assert_equal(new[:5], old[:5])
        np.testing.assert_equal(new[:, 1], old[:, 1])
        self.assertEqual((last, age, scale), (last2, age2, scale2))
        self.assertGreater(new[-1, 0], new[-2, 0])
        self.assertGreater(new[-2, 0], old[-2, 0])
        self.assertLessEqual(new[-1, 0] * scale, 14)

    def test_fallback_and_no_trailing_gap(self):
        for x in [[4, np.nan, np.nan], [3, 5, np.nan], [2, np.nan, 4, 7]]:
            x = np.asarray(x, float)
            np.testing.assert_equal(
                trend_features(x, "grid_gru")[0], features(x, "grid_gru")[0]
            )


if __name__ == "__main__":
    unittest.main()
