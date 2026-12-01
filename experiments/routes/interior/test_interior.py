import unittest
import numpy as np
from run import fill_windows
from models import simple


class Trace:
    def __init__(self):
        self.contexts = {}

    def batch(self, contexts, horizon, stage):
        self.contexts[stage] = contexts
        return [x[-1] + np.arange(1, horizon + 1) for x in contexts]


class InteriorTests(unittest.TestCase):
    def test_time_alignment_and_issuance_boundary(self):
        full = np.array([np.nan, 10, 11, np.nan, np.nan, 30, 31, np.nan, 999.0])
        trace = Trace()
        fills, _ = fill_windows([full[:8]], trace)
        np.testing.assert_equal(trace.contexts["left"][0], [np.nan, 10, 11])
        np.testing.assert_equal(trace.contexts["right"][0], [np.nan, 31, 30])
        np.testing.assert_allclose(
            fills["bidirectional"][0][3:5], [(2 * 12 + 32) / 3, (13 + 2 * 31) / 3]
        )
        np.testing.assert_equal(fills["left"][0][3:5], [12, 13])
        full[-1] = -999
        again, _ = fill_windows([full[:8]], Trace())
        for method in fills:
            np.testing.assert_equal(again[method], fills[method])
            np.testing.assert_equal(
                fills[method][0][[0, 1, 2, 5, 6, 7]], [np.nan, 10, 11, 30, 31, 31]
            )

    def test_identical_fallback_with_too_few_observations(self):
        x = np.array([1.0, np.nan, 3.0, 4.0, np.nan, 9.0, np.nan])
        fills, ledger = fill_windows([x], Trace())
        self.assertEqual(ledger.left_short.tolist(), [True, False])
        self.assertEqual(ledger.right_short.tolist(), [False, True])
        self.assertTrue(ledger.fallback.all())
        for arr in fills.values():
            np.testing.assert_equal(arr[0], simple(x))


if __name__ == "__main__":
    unittest.main()
