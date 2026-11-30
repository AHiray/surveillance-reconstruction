"""Integration checks for causal feedback and frozen-split evaluation.

These tests use synthetic labels and cached predictions, not study outcomes.
They require no model inference or network requests.
"""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from wastewater_fgr.evaluation import (
    adaptive_prediction,
    baseline_concentration,
    feedback_features,
    inverse,
    interval_error,
    method_predictions,
    origin_examples,
    softmax_weights,
    validate_cache,
)
from wastewater_fgr.forecasting import BASE_NAMES, KINDS, observation_mask
from scripts.diagnose_adaptation import METRICS, average_ranks, macro_summary, rank_correlation


class FeedbackIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.days = np.arange(0, 64, dtype=int)
        self.values = np.log10(1 + 2 + self.days / 30)
        self.mask = self.days % 3 != 1
        self.exact = self.days % 5 != 2
        self.origins = np.arange(0, 64, 7)
        self.forecasts = np.empty((len(self.origins), 5, 14))
        for i, u in enumerate(self.origins):
            self.forecasts[i] = self.values[u] + np.arange(5)[:, None] / 30 + np.arange(14)[None, :] / 500

    def stats(self, values=None, forecasts=None, horizon=14, lag=2):
        return feedback_features(
            42, self.origins, self.forecasts if forecasts is None else forecasts,
            self.days, self.values if values is None else values, self.exact,
            self.mask, lag, horizon, 0.2, "cdc",
        )

    def assert_stats_equal(self, left, right):
        np.testing.assert_array_equal(left[0], right[0])
        np.testing.assert_array_equal(left[1], right[1])
        self.assertEqual(left[2:], right[2:])

    def test_future_hidden_and_censored_labels_cannot_change_feedback(self):
        baseline = self.stats()
        for excluded in [self.days + 2 > 42, ~self.mask, ~self.exact]:
            with self.subTest(excluded=int(excluded.sum())):
                poisoned = self.values.copy()
                poisoned[excluded] = np.nan
                self.assert_stats_equal(baseline, self.stats(values=poisoned))

    def test_immature_forecasts_and_unused_horizon_tail_cannot_change_feedback(self):
        baseline = self.stats(horizon=7)
        altered = self.forecasts.copy()
        altered[:, :, 7:] = np.nan
        altered[self.origins + 7 + 2 > 42] = np.nan
        self.assert_stats_equal(baseline, self.stats(forecasts=altered, horizon=7))

    def test_maturity_requires_complete_horizon_and_reporting_delay(self):
        origins = np.array([0, 7, 14])
        forecasts = np.ones((3, 5, 14))
        days = np.array([2, 6, 9, 13, 16, 20])
        values = np.ones(len(days))
        flags = np.ones(len(days), dtype=bool)
        at15 = feedback_features(15, origins, forecasts, days, values, flags, flags, 2, 14, 1, "cdc")
        at16 = feedback_features(16, origins, forecasts, days, values, flags, flags, 2, 14, 1, "cdc")
        self.assertEqual(at15[2], 0)
        self.assertEqual(at16[2], 1)
        self.assertEqual(at16[3], 4)
        self.assertEqual(at16[4], 15)  # Last retained target day 13 + lag 2.

    def test_actual_calendar_offsets_determine_prediction_targets(self):
        forecasts = np.zeros((1, 5, 14))
        forecasts[0, 0, :] = np.arange(101, 115)
        flags = np.ones(2, dtype=bool)
        stats = feedback_features(17, np.array([10]), forecasts, np.array([12, 16]),
                                  np.array([102.0, 106.0]), flags, flags, 0, 7, 2, "cdc")
        np.testing.assert_allclose(stats[0], [0, 52, 52, 52, 52])
        self.assertEqual(stats[3], 2)

    def test_rise_uses_original_concentration_not_log_plus_one_difference(self):
        # 1 -> 1.3 is a 30% rise, but log10(2.3)-log10(2) < log10(1.25).
        days = np.array([0, 7])
        y = np.log10(1 + np.array([1.0, 1.3]))
        forecasts = np.full((1, 5, 14), np.log10(2.0))
        forecasts[0, 0] = np.log10(2.3)
        flags = np.ones(2, dtype=bool)
        stats = feedback_features(7, np.array([0]), forecasts, days, y, flags, flags, 0, 7, 1, "cdc")
        np.testing.assert_array_equal(stats[1], [0, 1, 1, 1, 1])
        self.assertLess(y[1] - y[0], np.log10(1.25))
        np.testing.assert_allclose(inverse(y, "cdc"), [1.0, 1.3])
        np.testing.assert_allclose(inverse(np.log10([1e-5, 2e-5]), "stanford"), [1e-5, 2e-5])

    def test_reference_baseline_rejects_unavailable_and_nonexact_labels(self):
        days = np.array([0, 5, 8, 9, 10])
        y = np.log10(1 + np.array([1, 3, 1000, 2000, 3000]))
        mask = np.array([True, True, False, True, True])
        exact = np.array([True, True, True, False, True])
        base = baseline_concentration(10, days, y, exact, mask, lag=2, dataset="cdc")
        self.assertAlmostEqual(base, 2.0)

    def test_equal_weights_when_feedback_is_insufficient_or_losses_equal(self):
        np.testing.assert_allclose(softmax_weights(np.array([100, 0, 20, 30]), 32, 2), 0.25)
        current = np.arange(5, dtype=float)[:, None] * np.ones((1, 7))
        stats = (np.zeros(5), np.zeros(5), 4, 8, 42)
        fgr, entropy = adaptive_prediction(current, stats, 42, "fgr", eta=32)
        np.testing.assert_allclose(fgr, 1.5)
        self.assertAlmostEqual(entropy, np.log(4))
        robust, entropy5 = adaptive_prediction(current, stats, 42, "robust_fgr5", eta=32, tau=12)
        np.testing.assert_allclose(robust, 2.0)
        self.assertAlmostEqual(entropy5, np.log(5))
        plain5, plain_entropy5 = adaptive_prediction(current, stats, 42, "fgr5", eta=32)
        np.testing.assert_allclose(plain5, 2.0)
        self.assertAlmostEqual(plain_entropy5, np.log(5))

    def test_shrinkage_is_the_declared_convex_combination(self):
        errors = np.array([0.0, 0.2, 0.4, 0.6, 0.8])
        stats = (errors, np.zeros(5), 5, 3, 28)
        # Identity forecasts make each output coordinate equal its weight.
        prediction, entropy = adaptive_prediction(np.eye(5), stats, 42, "robust_fgr5", eta=8, tau=12)
        alpha = 3 / 15 * np.exp(-14 / 28)
        expected = alpha * softmax_weights(errors, 8, 5) + (1 - alpha) / 5
        np.testing.assert_allclose(prediction, expected)
        self.assertAlmostEqual(float(prediction.sum()), 1)
        self.assertTrue(np.all(prediction > 0))
        unshrunk, _ = adaptive_prediction(np.eye(5), stats, 42, "fgr5", eta=8)
        np.testing.assert_allclose(unshrunk, softmax_weights(errors, 8, 5))
        self.assertGreater(entropy, -float(np.sum(softmax_weights(errors, 8, 5) * np.log(softmax_weights(errors, 8, 5)))))
        stale_stats = (*stats[:4], -14)
        stale, _ = adaptive_prediction(np.eye(5), stale_stats, 42, "robust_fgr5", eta=8, tau=12)
        self.assertLess(np.linalg.norm(stale - 0.2), np.linalg.norm(prediction - 0.2))

    def test_mask_decisions_are_stable_when_future_dates_are_appended(self):
        prefix = np.array([1, 3, 7, 12, 16, 19])
        extended = np.r_[prefix, [22, 28, 31, 50]]
        for scenario in ["native", "weekly", "outage"]:
            for seed in [0, 1, 2]:
                np.testing.assert_array_equal(observation_mask(prefix, scenario, seed, "site"),
                                              observation_mask(extended, scenario, seed, "site")[:len(prefix)])


class EvaluationSplitTests(unittest.TestCase):
    def run_fixture(self):
        days = np.arange(0, 141)
        origins = np.array([42, 49, 56, 63, 70, 77, 84, 91, 98, 105])
        return {
            "meta": {"lag": 0, "dataset": "cdc", "scenario": "native"},
            "days": days,
            "values": np.ones(len(days)),
            "exact": np.ones(len(days), dtype=bool),
            "mask": np.ones(len(days), dtype=bool),
            "scale": 1.0,
            "validation_start": 50,
            "test_start": 100,
            "cache": {"origins": origins, "forecasts": np.ones((len(origins), 5, 14)),
                      "baselines": np.ones((len(origins), len(BASE_NAMES), 14))},
        }

    def test_validation_targets_never_touch_test_period(self):
        run = self.run_fixture()
        examples = list(origin_examples(run, only_validation=True))
        self.assertTrue(examples)
        for example in examples:
            self.assertLess(example["origin"] + example["horizon"], 100)
            self.assertTrue(np.all(run["days"][example["targets"]] < 100))
            self.assertEqual(example["split"], "validation")
        # Seven-day forecasts survive where fourteen-day forecasts would cross.
        self.assertIn((91, 7), [(x["origin"], x["horizon"]) for x in examples])
        self.assertNotIn((91, 14), [(x["origin"], x["horizon"]) for x in examples])

    def test_test_value_perturbation_cannot_change_validation_feedback(self):
        run = self.run_fixture()
        original = list(origin_examples(run, only_validation=True))
        changed = dict(run, values=run["values"].copy())
        changed["values"][run["days"] >= 100] = np.nan
        altered = list(origin_examples(changed, only_validation=True))
        self.assertEqual(len(original), len(altered))
        for a, b in zip(original, altered):
            np.testing.assert_array_equal(a["stats"][0], b["stats"][0])
            np.testing.assert_array_equal(a["stats"][1], b["stats"][1])
            self.assertEqual(a["stats"][2:], b["stats"][2:])

    def test_every_method_uses_the_identical_horizon_and_candidate_order(self):
        run = self.run_fixture()
        run["cache"]["forecasts"][:] = np.arange(5)[None, :, None]
        example = next(origin_examples(run))
        outputs = method_predictions(run, example, selected={})
        for name, (prediction, _) in outputs.items():
            with self.subTest(method=name):
                self.assertEqual(prediction.shape, (example["horizon"],))
                self.assertTrue(np.isfinite(prediction).all())
        np.testing.assert_allclose(outputs["equal4"][0], 1.5)
        np.testing.assert_allclose(outputs["equal5"][0], 2)
        np.testing.assert_allclose(outputs["native_missing"][0], 4)


class CacheAndCensoringTests(unittest.TestCase):
    def test_stale_or_misaligned_cache_is_rejected(self):
        expected = {"data_sha256": "data-v1", "core_sha256": "core-v1",
                    "generator_sha256": "generator-v1", "candidates": KINDS,
                    "baseline_names": BASE_NAMES, "horizon": 14, "context": 256,
                    "model_revision": "model-v1"}
        meta = dict(expected, stream_id="test-site", seed=0, scenario="native")
        group = pd.DataFrame({"day": [1, 3, 7]})
        cache = {"origins": np.array([14, 21]), "forecasts": np.ones((2, 5, 14)),
                 "baselines": np.ones((2, len(BASE_NAMES), 14)),
                 "mask": np.ones(3, dtype=bool), "staleness": np.array([7, 14])}
        with patch("wastewater_fgr.evaluation.expected_cache_signature", return_value=expected):
            validate_cache(meta, cache, group, "synthetic")
            for key in ["data_sha256", "core_sha256", "generator_sha256", "model_revision"]:
                with self.subTest(stale_key=key):
                    with self.assertRaisesRegex(ValueError, "Stale/incompatible"):
                        validate_cache(dict(meta, **{key: "outdated"}), cache, group, "synthetic")
            with self.assertRaisesRegex(ValueError, "Stale/incompatible"):
                validate_cache(dict(meta, candidates=list(reversed(KINDS))), cache, group, "synthetic")
            with self.assertRaisesRegex(ValueError, "mask"):
                validate_cache(meta, dict(cache, mask=np.array([True, False, True])), group, "synthetic")
            with self.assertRaisesRegex(ValueError, "shape"):
                validate_cache(meta, dict(cache, forecasts=cache["forecasts"][:, :, :7]), group, "synthetic")

    def test_nondetect_interval_metric_does_not_treat_proxy_as_exact_truth(self):
        run = {"meta": {"dataset": "cdc"}, "days": np.array([1, 2]),
               "group": pd.DataFrame({"censor_lower": [0, 10], "censor_upper": [10, 10]})}
        ex = {"origin": 0, "targets": np.array([True, True])}
        # Any value inside [0,10] at the censored observation has zero interval loss.
        low_prediction = np.log10(1 + np.array([1, 20]))
        high_prediction = np.log10(1 + np.array([9, 20]))
        expected = (np.log10(21) - np.log10(11)) / 2
        self.assertAlmostEqual(interval_error(low_prediction, ex, run), expected)
        self.assertAlmostEqual(interval_error(high_prediction, ex, run), expected)


class MechanismSummaryTests(unittest.TestCase):
    def test_tied_rank_correlation_and_undefined_constant_ranking(self):
        np.testing.assert_allclose(average_ranks([1, 2, 2, 4]), [1, 2.5, 2.5, 4])
        self.assertAlmostEqual(rank_correlation(np.array([1, 2, 2, 4]), np.array([4, 2, 2, 1])), -1)
        self.assertTrue(np.isnan(rank_correlation(np.ones(4), np.arange(4))))

    def test_diagnostic_macro_mean_weights_sites_and_seeds_equally(self):
        rows = []
        # Site A: seed means 0 and 2 -> site mean 1. Site B: site mean 5.
        # The site-macro result must be 3 despite unequal origin counts.
        for site, seed, count, value in [("A", 0, 20, 0), ("A", 1, 1, 2), ("B", 0, 1, 5)]:
            for _ in range(count):
                row = {metric: float(value) for metric in METRICS}
                row.update(dataset="synthetic", scenario="native", stream_id=site, seed=seed, rank_defined=1)
                rows.append(row)
        summary = macro_summary(pd.DataFrame(rows), ["dataset", "scenario"])[0]
        self.assertAlmostEqual(summary["fgr_mae"], 3)
        self.assertEqual(summary["n_sites"], 2)
        self.assertEqual(summary["n_origins"], 22)


if __name__ == "__main__":
    unittest.main()
