"""Information-boundary and numerical checks for the exploratory alternatives."""

import unittest

import numpy as np

from wastewater_fgr.core import forecast_local_linear_kalman
from wastewater_fgr.ideation import (
    blend_weights, feedback_by_date, robust_level_forecast, robust_trend_forecast,
)


class FeedbackTests(unittest.TestCase):
    def test_overlapping_targets_receive_one_date_weight(self):
        # Origin 0 sees dates 2,4; origin 2 sees 4. Date 4 has two forecasts.
        predictions = np.zeros((2, 2, 4))
        predictions[0, :, 1] = [8, 12]   # Signed errors: 2,-2 at date 2.
        predictions[0, :, 3] = [4, 14]   # Signed errors: 6,-4 at date 4.
        predictions[1, :, 1] = [0, 6]    # Signed errors: 10,4 at date 4.
        out = feedback_by_date(6, [0, 2], predictions, [2, 4], [10, 10],
                               [True, True], [True, True], 0, 4, 2)
        np.testing.assert_allclose(out["loss_origin"], [3.5, 1.75])
        np.testing.assert_allclose(out["loss_date"], [2.5, 1.5])
        np.testing.assert_allclose(out["residual_date"], [5, -1])
        self.assertEqual((out["n_backtests"], out["n_unique"]), (2, 2))
        self.assertEqual((out["latest"], out["age"]), (4, 2))

    def test_mask_censoring_future_and_unscored_forecasts_are_invisible(self):
        days = np.array([1, 2, 3, 4, 5, 7, 10])
        values = np.arange(len(days), dtype=float)
        mask = np.array([True, False, True, True, True, True, True])
        exact = np.array([True, True, False, True, True, True, True])
        predictions = np.zeros((3, 2, 4))
        a = feedback_by_date(6, [0, 2, 6], predictions, days, values, exact, mask, 1, 4, 1)
        poisoned_values = values.copy()
        poisoned_values[~(mask & exact & (days + 1 <= 6))] = np.nan
        poisoned_predictions = predictions.copy()
        poisoned_predictions[1:] = np.nan  # Entire horizons not yet released.
        poisoned_predictions[0, :, 1:3] = np.nan  # Masked/censored target dates.
        b = feedback_by_date(6, [0, 2, 6], poisoned_predictions, days,
                             poisoned_values, exact, mask, 1, 4, 1)
        for key in a:
            np.testing.assert_equal(a[key], b[key])
        self.assertEqual(a["n_backtests"], 1)

    def test_full_horizon_and_reporting_delay_are_required(self):
        predictions = np.zeros((2, 1, 4))
        args = ([0, 2], predictions, [1, 3, 5], [1, 1, 99],
                [True] * 3, [True] * 3)
        self.assertEqual(feedback_by_date(5, *args, 0, 4, 1)["n_backtests"], 1)
        self.assertEqual(feedback_by_date(7, *args, 2, 4, 1)["n_backtests"], 1)
        self.assertEqual(feedback_by_date(8, *args, 2, 4, 1)["n_backtests"], 2)

    def test_empty_feedback_and_visible_nonfinite_validation(self):
        empty = feedback_by_date(1, [0], np.full((1, 2, 4), np.nan),
                                 [2], [np.nan], [True], [True], 0, 4, 1)
        np.testing.assert_array_equal(empty["loss_date"], [0, 0])
        self.assertEqual(empty["n_unique"], 0)
        self.assertIsNone(empty["latest"])
        self.assertTrue(np.isinf(empty["age"]))
        with self.assertRaisesRegex(ValueError, "visible"):
            feedback_by_date(5, [0], np.zeros((1, 1, 4)),
                             [2], [np.nan], [True], [True], 0, 4, 1)
        with self.assertRaisesRegex(ValueError, "scored"):
            feedback_by_date(5, [0], np.full((1, 1, 4), np.nan),
                             [2], [1], [True], [True], 0, 4, 1)

    def test_window_and_requested_horizon_exclude_other_forecasts(self):
        predictions = np.zeros((2, 1, 6))
        predictions[0] = np.nan  # Outside trailing origin window.
        predictions[1, :, 4:] = np.nan  # Cached but not requested horizon.
        out = feedback_by_date(10, [0, 4], predictions, [5, 8, 9], [2, 4, 99],
                               [True] * 3, [True] * 3, 0, 4, 1, window_days=6)
        np.testing.assert_allclose(out["loss_date"], [3])
        self.assertEqual(out["n_backtests"], 1)


class BlendTests(unittest.TestCase):
    def test_fallback_and_support_shrinkage(self):
        np.testing.assert_allclose(blend_weights([np.nan, np.nan], 2, 2), [.5, .5])
        prior = np.array([3., 1.])
        np.testing.assert_allclose(blend_weights([np.nan, np.nan], 2, 2, prior), [.75, .25])
        loss = np.array([0., 1.])
        adaptive = blend_weights(loss, 2, 3)
        mixed = blend_weights(loss, 2, 3, prior, n_unique=4, age=0, tau=4)
        np.testing.assert_allclose(mixed, .5 * adaptive + .5 * np.array([.75, .25]))
        np.testing.assert_allclose(blend_weights(loss, 2, 3, prior, 0, 0, 4), [.75, .25])
        np.testing.assert_allclose(blend_weights(loss, 2, 3, prior, 4, np.inf, 4), [.75, .25])
        np.testing.assert_array_equal(prior, [3., 1.])

    def test_extreme_losses_stay_finite_and_normalized(self):
        weights = blend_weights([0, 1e300], 1e300, 3)
        np.testing.assert_array_equal(weights, [1, 0])
        self.assertEqual(weights.sum(), 1)
        with self.assertRaises(ValueError):
            blend_weights([0, np.nan], 1, 3)


class RobustForecastTests(unittest.TestCase):
    def test_constant_signal_and_robust_level_fallback(self):
        for method in (robust_level_forecast, robust_trend_forecast):
            np.testing.assert_allclose(method(30, [0, 3, 10, 20], [2, 2, 2, 2], 7), 2)
        np.testing.assert_allclose(robust_level_forecast(20, [1, 2], [2, 4], 3), 4)
        np.testing.assert_allclose(robust_level_forecast(20, [6, 7, 10, 19], [999, 1, 2, 100], 3), 2)

    def test_hidden_censored_and_unreleased_values_do_not_affect_forecasts(self):
        days = np.array([0, 2, 5, 8, 10, 20])
        values = np.array([1, 1.1, 50, 1.2, 100, 1.4])
        mask = np.array([True, True, False, True, True, True])
        poisoned = values.copy()
        poisoned[~mask | (days + 2 > 10)] = np.nan
        for method in (robust_level_forecast, robust_trend_forecast):
            a = method(10, days, values, 5, observed=mask, reporting_lag=2)
            b = method(10, days, poisoned, 5, observed=mask, reporting_lag=2)
            np.testing.assert_array_equal(a, b)

    def test_infinite_clip_matches_core_filter_and_includes_staleness(self):
        days, values = [0, 3, 10, 15], [1., 1.1, 1.4, 1.6]
        for ratio in (.0001, .001, .01):
            expected = forecast_local_linear_kalman(17, days, values, 7, q_over_r=ratio)
            actual = robust_trend_forecast(17, days, values, 7, q_over_r=ratio, clip=np.inf)
            np.testing.assert_allclose(actual, expected)
        first = robust_trend_forecast(15, days, values, 7, clip=np.inf)
        later = robust_trend_forecast(18, days, values, 4, clip=np.inf)
        np.testing.assert_allclose(first[3:], later)

    def test_clipping_reduces_single_measurement_spike(self):
        days, values = np.arange(10), np.zeros(10)
        values[-1] = 100
        clipped = robust_trend_forecast(9, days, values, 7, clip=2)
        ordinary = robust_trend_forecast(9, days, values, 7, clip=np.inf)
        self.assertLess(np.max(np.abs(clipped)), np.max(np.abs(ordinary)) / 10)


if __name__ == "__main__":
    unittest.main()
