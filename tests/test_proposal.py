"""Check the new runner's information boundaries and matched comparisons."""
import copy
import unittest

import numpy as np
import pandas as pd

from scripts import run_proposal as runner


class ProposalTests(unittest.TestCase):
    def fixture(self):
        days = np.arange(141)
        origins = np.arange(28, 120, 7)
        values = np.log10(1 + 10 + days / 20)
        forecasts = np.repeat(values[origins, None, None], 6, axis=1)
        forecasts = np.repeat(forecasts, 14, axis=2)
        forecasts[:, 4, :] += 10  # Native missingness is deliberately bad.
        forecasts[:, 5, :] += .01
        return dict(meta=dict(dataset="swiss", stream_id="a", scenario="weekly", seed=0, lag=0),
                    group=pd.DataFrame({"flow": np.ones(141)}), days=days, values=values,
                    exact=np.ones(141, bool), mask=days % 3 == 0, scale=1., role="development",
                    validation_start=50, test_start=100,
                    cache=dict(origins=origins, forecasts=forecasts, baselines=np.ones((len(origins), 4, 14))))

    def test_swiss_test_values_cannot_change_validation_selection(self):
        run = self.fixture()
        config = dict(eta_grid=[.5, 2.], direction_lambda_grid=[0., .25])
        before = runner.tune_swiss([run], config)
        poisoned = copy.deepcopy(run)
        poisoned["values"][poisoned["days"] >= 100] = np.nan
        self.assertEqual(before, runner.tune_swiss([poisoned], config))
        for ex in runner.examples(run):
            if ex["split"] == "validation":
                self.assertLess(ex["origin"] + ex["horizon"], 100)

    def test_flow_library_excludes_native_missing_candidate_and_keeps_target(self):
        run = self.fixture()
        selected = runner.tune_swiss([run], dict(eta_grid=[.5], direction_lambda_grid=[0.]))
        ex = next(runner.examples(run))
        forecasts = runner.predictions(run, ex, selected)
        current = run["cache"]["forecasts"][ex["index"], :, :ex["horizon"]]
        np.testing.assert_allclose(forecasts["equal_flow5"], current[[0, 1, 2, 3, 5]].mean(axis=0))
        self.assertEqual(ex["transform"], "cdc")  # Swiss uses log10(1+C), unlike Stanford.
        self.assertLess(forecasts["fgr_flow5"].max(), current[4].min())
        frame = runner.score([run], selected, [.25])
        matched = frame.groupby(["origin", "horizon"]).n_targets.nunique()
        self.assertTrue(matched.eq(1).all())

    def test_hidden_reconstruction_labels_are_evaluator_only(self):
        run = self.fixture()
        ex = next(runner.examples(run))
        before = runner.reconstruction_accuracy(run, ex["origin"])
        poisoned = copy.deepcopy(run)
        poisoned["values"][~run["mask"]] += 100
        after = runner.reconstruction_accuracy(poisoned, ex["origin"])
        self.assertGreater(after["linear"][0], before["linear"][0])
        other = next(runner.examples(poisoned))
        np.testing.assert_array_equal(ex["stats"][0], other["stats"][0])
        np.testing.assert_array_equal(ex["stats"][1], other["stats"][1])
        self.assertNotIn("equal4", before)  # A forecast mixture is not an imputed history.

    def test_requested_horizon_is_honored(self):
        run = self.fixture()
        run["horizons"] = [14]
        examples = list(runner.examples(run))
        self.assertTrue(examples)
        self.assertEqual({ex["horizon"] for ex in examples}, {14})

    def test_calendar_alarm_does_not_follow_future_sample_schedule(self):
        run = self.fixture()
        run["horizons"] = [14]
        selected = runner.tune_swiss([run], dict(eta_grid=[.5], direction_lambda_grid=[0.]))
        origin = 105
        index = np.flatnonzero(run["cache"]["origins"] == origin)[0]
        # One low day followed by six high days in the final forecast week.
        run["cache"]["forecasts"][index, 1, 7:] = np.log10(1 + np.array([1, 100, 100, 100, 100, 100, 100]))
        dense = runner.score([run], selected, [.25])
        sparse = copy.deepcopy(run)
        sparse["exact"][sparse["days"] > origin] = False
        sparse["exact"][sparse["days"] == origin + 8] = True
        sparse = runner.score([sparse], selected, [.25])
        a = dense[(dense.origin == origin) & (dense.method == "linear")].iloc[0]
        b = sparse[(sparse.origin == origin) & (sparse.method == "linear")].iloc[0]
        self.assertEqual(a.predicted_rise_calendar, 1.)
        self.assertEqual(a.predicted_rise_calendar, b.predicted_rise_calendar)
        self.assertEqual(a.predicted_rise, 1.)
        self.assertEqual(b.predicted_rise, 0.)


if __name__ == "__main__":
    unittest.main()
