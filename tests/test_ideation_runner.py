"""Nested selection, fixed surveillance targets and causal mixture checks."""

import copy
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

# The command-line driver imports its sibling bank module by script-local name.
with mock.patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts")] + sys.path):
    from scripts import run_ideation as runner
    from scripts.ideation_bank import NAMES


class IdeationRunnerTests(unittest.TestCase):
    def setUp(self):
        config = copy.deepcopy(runner.CFG)
        config["fit_cutoff"] = dict(cdc="2024-03-11", stanford="2024-03-11", swiss="2024-03-11")
        self.patch = mock.patch.object(runner, "CFG", config)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.base = runner.fc.day("2024-01-01")
        self.cutoff = runner.fc.day("2024-03-11")

    def fixture(self, lag=0):
        days = self.base + np.arange(181)
        origins = self.base + np.array([27, 28, 53, 54, 55, 56, 69, 70, 90, 125, 126, 139, 140, 154])
        n, k = len(origins), len(NAMES)
        predictions = np.ones((n, k, 14))
        predictions[:, 4] = 2  # Native Chronos and Kalman have distinct means.
        return dict(meta=dict(dataset="cdc", stream_id="A", scenario="weekly", seed=0, lag=lag),
                    role="development", days=days, values=np.full(len(days), np.log10(11.)),
                    exact=np.ones(len(days), bool), mask=np.ones(len(days), bool), scale=1.,
                    validation_start=self.base+28, test_start=self.base+140,
                    origins=origins, predictions=predictions, names=list(NAMES),
                    feedback_loss_origin=np.zeros((n, k)), feedback_loss_date=np.zeros((n, k)),
                    feedback_residual_date=np.zeros((n, k)), n_backtests=np.full(n, 4),
                    n_unique=np.full(n, 12), feedback_age=np.full(n, 7.), sample_age=np.zeros(n))

    def test_fit_audit_windows_have_strict_full_horizon_boundaries(self):
        for lag in (0, 2):
            run = self.fixture(lag)
            frame = runner.score_run(run, run["predictions"][:, 4], "screen")
            fit = frame[frame.split == "fit"]
            audit = frame[frame.split == "audit"]
            self.assertFalse(fit.empty)
            self.assertFalse(audit.empty)
            self.assertTrue((fit.origin + 14 + lag < self.cutoff).all())
            self.assertTrue((audit.origin >= self.cutoff).all())
            self.assertTrue((frame.origin + 14 + lag < run["test_start"]).all())
            self.assertFalse((frame.origin == self.cutoff - 14 - lag).any())
            self.assertFalse((frame.origin < run["validation_start"]).any())
            self.assertFalse((frame.origin >= run["test_start"]).any())

    def test_fitting_excludes_audit_and_transfer_sites(self):
        rows = pd.DataFrame(dict(split=["fit", "audit", "fit", "test"],
                                 role=["development", "development", "transfer", "development"],
                                 marker=[1, 2, 3, 4]))
        self.assertEqual(runner.fit_rows(rows).marker.tolist(), [1])

    def test_test_truth_poisoning_cannot_change_development_scores(self):
        run = self.fixture()
        poisoned = copy.deepcopy(run)
        poisoned["values"][poisoned["days"] >= poisoned["test_start"]] = np.nan
        params = dict(q=.01, alpha=.5)
        before = runner.evaluate([run], "static_diverse", params, "screen")
        after = runner.evaluate([poisoned], "static_diverse", params, "screen")
        pd.testing.assert_frame_equal(before, after)

    def test_screen_never_consumes_original_test_predictions_or_feedback(self):
        run = self.fixture()
        poisoned = copy.deepcopy(run)
        held_out = run["origins"] >= run["test_start"]
        for key in ("predictions", "feedback_loss_origin", "feedback_loss_date", "feedback_residual_date"):
            poisoned[key][held_out] = np.nan
        poisoned["values"][poisoned["days"] >= poisoned["test_start"]] = np.nan
        params = dict(q=.01, alpha=.5, eta=2., tau=4.)
        before = runner.evaluate([run], "shrunk_unique", params, "screen")
        after = runner.evaluate([poisoned], "shrunk_unique", params, "screen")
        pd.testing.assert_frame_equal(before, after)

    def test_changing_audit_truth_cannot_change_fit_statistics(self):
        run = self.fixture()
        poisoned = copy.deepcopy(run)
        poisoned["values"][poisoned["days"] >= self.cutoff] += 1.
        params = dict(q=.01, alpha=.5)
        before = runner.fit_rows(runner.evaluate([run], "static_diverse", params, "screen"))
        after = runner.fit_rows(runner.evaluate([poisoned], "static_diverse", params, "screen"))
        pd.testing.assert_frame_equal(before, after)
        self.assertEqual(runner.calibrate(before), runner.calibrate(after))

    def test_macro_weights_phases_then_sites_equally(self):
        frame = pd.DataFrame(dict(stream_id=["A"]*6+["B"], seed=[0]*5+[1, 0],
                                  score=[0.]*5+[10., 20.]))
        self.assertEqual(runner.macro(frame, "score"), 12.5)
        oversampled = pd.concat([frame, frame[(frame.stream_id == "A") & (frame.seed == 0)]])
        self.assertEqual(runner.macro(oversampled, "score"), 12.5)

    def test_calibration_uses_macro_fpr_and_preserves_truth(self):
        # Site A contributes 100 false-alarm opportunities; site B contributes
        # only one. Equal-site FPR is 0.5, rather than the row-pooled 100/101.
        negatives = pd.DataFrame(dict(stream_id=["A"]*100+["B"], seed=0,
                                      origin=np.arange(101), trend_valid=True,
                                      actual_rise=0., risk_ratio=[2.]*100+[0.]))
        positives = pd.DataFrame(dict(stream_id=["A", "A", "B"], seed=0,
                                      origin=[102, 103, 104], trend_valid=True,
                                      actual_rise=1., risk_ratio=1.5))
        frame = pd.concat([negatives, positives], ignore_index=True)
        original = frame.actual_rise.copy()
        with mock.patch.dict(runner.CFG, alarm_ratio_thresholds=[1., 2.5, "infinity"], alarm_fpr_budget=.5):
            selected = runner.calibrate(frame)
        self.assertTrue(selected["available"])
        self.assertEqual(selected["threshold"], 1.)
        self.assertEqual(selected["fit_fpr"], .5)
        pd.testing.assert_series_equal(original, frame.actual_rise)
        self.assertEqual(runner.alarms(frame, 1.)["sensitivity"], 1.)
        self.assertEqual(runner.alarms(frame, 2.5)["sensitivity"], 0.)

    def test_calibration_counts_distinct_origins_and_has_explicit_fallback(self):
        frame = pd.DataFrame(dict(stream_id=["A"]*6, seed=[0, 1, 2, 0, 1, 2],
                                  origin=[1, 1, 1, 2, 2, 2], trend_valid=True,
                                  actual_rise=[1., 1., 1., 0., 0., 0.], risk_ratio=2.))
        selected = runner.calibrate(frame)
        self.assertFalse(selected["available"])
        self.assertEqual(selected["threshold"], "infinity")
        support = runner.alarms(frame, np.inf)
        self.assertEqual((support["positives"], support["negatives"]), (1, 1))
        self.assertEqual((support["sensitivity"], support["fpr"]), (0., 0.))

    def test_no_positive_fit_labels_gives_same_fallback_for_every_blend(self):
        run = self.fixture()  # Constant observations imply no true rises.
        losses = []
        for alpha in (0., .5, 1.):
            frame = runner.fit_rows(runner.evaluate(
                [run], "utility_diverse", dict(q=.01, alpha=alpha), "revise"))
            calibration = runner.calibrate(frame)
            self.assertFalse(calibration["available"])
            self.assertEqual(calibration["threshold"], "infinity")
            losses.append(runner.macro(frame, "mae"))
        # With the common unavailable calibration, all candidates use the
        # same MAE ranking branch; an attractive alarm cannot change it.
        self.assertLess(losses[0], losses[1])
        self.assertLess(losses[1], losses[2])

    def test_rise_truth_is_fixed_at_25_percent_independent_of_alarm(self):
        run = self.fixture()
        origin = self.base+28
        future = (run["days"] > origin) & (run["days"] <= origin+14)
        run["values"][future] = np.log10(14.)  # 13 / 10 = 1.30 observed rise.
        predictions = np.full((len(run["origins"]), 14), np.log10(13.))  # Forecast ratio 1.20.
        frame = runner.score_run(run, predictions, "screen")
        row = frame[frame.origin == origin]
        self.assertEqual(row.actual_rise.iloc[0], 1.)
        self.assertAlmostEqual(row.risk_ratio.iloc[0], 1.2)
        self.assertEqual(runner.alarms(row, 1.25)["sensitivity"], 0.)
        self.assertEqual(runner.alarms(row, 1.1)["sensitivity"], 1.)
        run["values"][future] = np.log10(13.)  # Actual 20% rise is not the event.
        changed = runner.score_run(run, predictions, "screen")
        self.assertEqual(changed[changed.origin == origin].actual_rise.iloc[0], 0.)

    def test_alarm_prediction_uses_full_calendar_week_not_future_sample_dates(self):
        run = self.fixture()
        origin = self.base+70
        index = np.flatnonzero(run["origins"] == origin)[0]
        predictions = np.ones((len(run["origins"]), 14))
        predictions[index, -7:] = np.log10(1 + np.array([1., 100., 100., 100., 100., 100., 100.]))
        dense = runner.score_run(run, predictions, "screen")
        sparse = copy.deepcopy(run)
        sparse["exact"][sparse["days"] > origin] = False
        sparse["exact"][sparse["days"] == origin+8] = True
        fewer = runner.score_run(sparse, predictions, "screen")
        a = dense[dense.origin == origin].iloc[0]
        b = fewer[fewer.origin == origin].iloc[0]
        self.assertAlmostEqual(a.risk_ratio, 10.)
        self.assertEqual(a.risk_ratio, b.risk_ratio)

    def test_static_mixture_endpoints_and_bias_support_gate(self):
        run = self.fixture()
        for alpha, name in ((0., "kalman_0.01"), (1., "chronos_missing")):
            out = runner.predict(run, "static_diverse", dict(q=.01, alpha=alpha))
            np.testing.assert_array_equal(out, run["predictions"][:, run["names"].index(name)])
        run["feedback_residual_date"][:] = 100.
        run["n_backtests"][:2] = [2, 3]
        out = runner.predict(run, "bias_diverse", dict(q=.01, alpha=.5))
        # The residual is capped at .5*scale and then shrunk by 12/(12+12).
        np.testing.assert_allclose(out[0], 1.5)
        np.testing.assert_allclose(out[1:], 1.75)
        poisoned = copy.deepcopy(run)
        poisoned["values"][:] = np.nan
        np.testing.assert_array_equal(
            out, runner.predict(poisoned, "bias_diverse", dict(q=.01, alpha=.5)))
        run["feedback_residual_date"][:] = -100.
        negative = runner.predict(run, "bias_diverse", dict(q=.01, alpha=.5))
        np.testing.assert_allclose(negative[0], 1.5)
        np.testing.assert_allclose(negative[1:], 1.25)

    def test_refit_requires_written_lock_before_loading_or_scoring_data(self):
        with mock.patch.object(runner, "OUT", Path("/nonexistent-ideation-test-output")), \
                mock.patch.object(runner, "load_banks") as loader:
            with self.assertRaisesRegex(RuntimeError, "lock"):
                runner.run_stage("refit")
            loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
