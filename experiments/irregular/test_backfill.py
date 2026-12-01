"""Local model-protocol checks; run alongside the reproduction commands."""

import unittest

import numpy as np
from models import backfill, simple, features


class PrefixPredictor:
    def batch(self, contexts, horizon, stage):
        return [np.repeat(np.nanmean(x), horizon) for x in contexts]


class InputTests(unittest.TestCase):
    def test_left_only_backfill(self):
        x = np.array([np.nan, 2.0, np.nan, 4.0, np.nan, np.nan, 12.0, np.nan])
        changed = x.copy()
        changed[6] = 1200
        filled, fallback = backfill([x, changed], PrefixPredictor())
        np.testing.assert_equal(filled[0][:6], [np.nan, 2.0, 2.0, 4.0, 3.0, 3.0])
        np.testing.assert_equal(filled[0][:6], filled[1][:6])
        np.testing.assert_equal(fallback, [1, 1])
        self.assertNotEqual(simple(x)[4], simple(changed)[4])

    def test_timing_ablation(self):
        a = np.array([1.0, np.nan, 3.0, np.nan, np.nan])
        b = np.array([np.nan, 1.0, np.nan, np.nan, 3.0])
        for first, second in zip(
            features(a, "no_time_gru"), features(b, "no_time_gru")
        ):
            np.testing.assert_equal(first, second)
        self.assertNotEqual(features(a, "time_gru")[2], features(b, "time_gru")[2])


if __name__ == "__main__":
    unittest.main()
