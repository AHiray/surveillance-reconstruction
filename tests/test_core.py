"""Meaningful information-boundary tests, runnable with stdlib unittest."""

import unittest

import numpy as np

from wastewater_fgr.core import (
    BacktestForecast,
    RECONSTRUCTIONS,
    feedback_weights,
    forecast_damped_local_trend,
    forecast_local_level_kalman,
    forecast_local_linear_kalman,
    forecast_persistence,
    reconstruction,
    visible_observations,
)


class CausalityTests(unittest.TestCase):
    def test_future_perturbation_changes_no_context_or_baseline(self):
        days = np.array([0, 3, 6, 9, 12, 15])
        original = np.array([1.0, 1.1, 1.3, 1.2, 1.8, 2.0])
        altered = original.copy()
        altered[days > 9] = np.nan
        for kind in RECONSTRUCTIONS:
            with self.subTest(kind=kind):
                a = reconstruction(9, days, original, kind, context_length=16)
                b = reconstruction(9, days, altered, kind, context_length=16)
                np.testing.assert_array_equal(a, b)
        for method in [forecast_persistence, forecast_damped_local_trend, forecast_local_level_kalman, forecast_local_linear_kalman]:
            with self.subTest(method=method.__name__):
                np.testing.assert_array_equal(method(9, days, original, 7), method(9, days, altered, 7))

    def test_persistent_mask_hides_past_values_from_context_and_feedback(self):
        days = np.arange(0, 22, 3)
        values = 1 + days / 30.0
        observed = np.array([True, False, True, False, True, False, True, True])
        poisoned = values.copy()
        poisoned[~observed] = np.nan
        for kind in RECONSTRUCTIONS:
            np.testing.assert_array_equal(
                reconstruction(21, days, values, kind, observed=observed),
                reconstruction(21, days, poisoned, kind, observed=observed),
            )
        backtests = [BacktestForecast(u, np.array([[1.2] * 7, [2.0] * 7])) for u in [0, 7, 14]]
        a = feedback_weights(21, backtests, days, values, observed=observed)
        b = feedback_weights(21, backtests, days, poisoned, observed=observed)
        np.testing.assert_array_equal(a.losses, b.losses)
        np.testing.assert_array_equal(a.weights, b.weights)

    def test_reporting_delay_filters_recent_collections(self):
        d, y = visible_observations(10, [0, 5, 9], [1, 2, 999], reporting_lag=2)
        np.testing.assert_array_equal(d, [0, 5])
        np.testing.assert_array_equal(y, [1, 2])
        self.assertEqual(forecast_persistence(10, [0, 5, 9], [1, 2, 999], 1, reporting_lag=2)[0], 2)

    def test_incomplete_horizon_cannot_enter_weights(self):
        days = np.array([2, 5, 8, 11, 14, 17, 20])
        values = np.ones(len(days))
        records = [BacktestForecast(0, np.array([[1.0] * 7, [2.0] * 7])),
                   BacktestForecast(7, np.array([[2.0] * 7, [1.0] * 7]))]
        # At day 13, origin 7's seven-day horizon has not matured.
        result = feedback_weights(13, records, days, values, min_backtests=1)
        self.assertEqual(result.n_backtests, 1)
        np.testing.assert_allclose(result.losses, [0, 1])
        self.assertGreater(result.weights[0], result.weights[1])
        # A reporting lag delays eligibility even after the collection window.
        delayed = feedback_weights(15, records, days, values, reporting_lag=2, min_backtests=1)
        self.assertEqual(delayed.n_backtests, 1)

    def test_actual_calendar_offset_not_row_index_is_scored(self):
        predictions = np.array([[11, 12, 13, 14, 15, 16, 17], [0] * 7], dtype=float)
        result = feedback_weights(7, [BacktestForecast(0, predictions)], [2, 6], [12, 16], min_backtests=1)
        np.testing.assert_allclose(result.losses, [0, 14])

    def test_fallback_uses_only_genuine_feedback(self):
        result = feedback_weights(30, [], [0, 7, 14], [1, 2, 3], n_candidates=3)
        self.assertTrue(result.fallback)
        self.assertEqual(result.n_targets, 0)
        np.testing.assert_allclose(result.weights, [1 / 3] * 3)
        self.assertTrue(np.all(np.isnan(result.losses)))

    def test_reconstructions_preserve_samples_and_leading_unknowns(self):
        for kind in RECONSTRUCTIONS:
            out = reconstruction(10, [3, 6, 9], [1, 3, 2], kind, context_length=11)
            np.testing.assert_array_equal(out[[3, 6, 9]], [1, 3, 2])
            self.assertTrue(np.all(np.isnan(out[:3])))
        linear = reconstruction(10, [3, 6, 9], [1, 3, 2], "linear", context_length=11)
        self.assertEqual(linear[-1], 2)
        missing = reconstruction(10, [3, 6, 9], [1, 3, 2], "missing", context_length=11)
        self.assertTrue(np.isnan(missing[4]))

    def test_kalman_filter_respects_elapsed_days(self):
        close = forecast_local_level_kalman(2, [0, 1, 2], [0, 0, 10], 1, observation_variance=1, process_variance=0.1)
        far = forecast_local_level_kalman(21, [0, 1, 21], [0, 0, 10], 1, observation_variance=1, process_variance=0.1)
        self.assertGreater(far[0], close[0])

    def test_duplicate_dates_require_explicit_preprocessing(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            visible_observations(10, [1, 1], [2, 3])

    def test_local_linear_filter_is_calendar_translation_invariant(self):
        days = np.array([0, 3, 10, 15])
        values = np.array([1.0, 1.1, 1.4, 1.6])
        original = forecast_local_linear_kalman(17, days, values, 7)
        translated = forecast_local_linear_kalman(2017, days + 2000, values, 7)
        np.testing.assert_allclose(original, translated)
        self.assertTrue(np.all(np.diff(original) > 0))

    def test_all_baselines_preserve_a_constant_signal(self):
        for method in [forecast_persistence, forecast_damped_local_trend, forecast_local_level_kalman, forecast_local_linear_kalman]:
            with self.subTest(method=method.__name__):
                out = method(30, [0, 3, 10, 20], [2, 2, 2, 2], 14)
                np.testing.assert_allclose(out, 2)


if __name__ == "__main__":
    unittest.main()
