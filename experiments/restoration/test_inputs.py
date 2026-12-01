import unittest

import numpy as np

from run import inputs


class RestorationInputs(unittest.TestCase):
    def test_only_hidden_channel_values_differ(self):
        raw = np.arange(26, dtype=float) ** 2
        for start in (4, 21, 22):
            x, codes, endpoint, err = inputs(raw, start)
            retained = np.isfinite(x)
            self.assertEqual(retained.sum(), 22)
            scale = raw[retained].mean()
            for z, last, age, s in codes.values():
                np.testing.assert_equal(z[:, 1], retained)
                np.testing.assert_allclose(
                    z[retained, 0] * scale, raw[retained], rtol=1e-6
                )
                self.assertEqual((last, age, s), (25, 0, scale))
            np.testing.assert_equal(codes["none"][0][~retained, 0], 0)
            np.testing.assert_allclose(
                codes["restored"][0][~retained, 0] * scale, raw[~retained], rtol=1e-6
            )
            if start == 22:
                self.assertTrue(np.isnan(endpoint))
                self.assertTrue(
                    np.allclose(codes["linear"][0][~retained, 0] * scale, raw[21])
                )

    def test_hidden_peak_only_reaches_diagnostic_arm(self):
        raw = np.array([4.0] * 26)
        altered = raw.copy()
        altered[6] = 1000
        _, a, endpoint, err = inputs(raw, 4)
        _, b, new_endpoint, new_err = inputs(altered, 4)
        self.assertEqual(endpoint, new_endpoint)
        self.assertGreater(new_err, err)
        for arm in ("none", "linear"):
            np.testing.assert_equal(a[arm][0], b[arm][0])
            self.assertEqual(a[arm][3], b[arm][3])
        self.assertNotEqual(a["restored"][0][6, 0], b["restored"][0][6, 0])


if __name__ == "__main__":
    unittest.main()
