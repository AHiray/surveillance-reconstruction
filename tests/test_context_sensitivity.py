"""Causal clipping, support attrition and historical parity for context runs."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ideation_bank as bank
from context_components import build_run


class CapturingForecaster:
    def __init__(self):
        self.contexts = None

    def predict(self, contexts):
        self.contexts = contexts.copy()
        return np.repeat(np.nanmean(contexts, axis=1)[:, None], 14, axis=1)


def source(days=None, origins=None, mask=None):
    days = np.arange(351) if days is None else np.asarray(days)
    origins = np.arange(256, 326, 7) if origins is None else np.asarray(origins)
    mask = days % 3 == 0 if mask is None else np.asarray(mask)
    return dict(meta=dict(dataset="cdc", stream_id="synthetic", scenario="outage", seed=0, lag=0),
                days=days, values=5 + days / 100, mask=mask,
                exact=np.ones(len(days), dtype=bool), scale=0.1,
                role="development", validation_start=256, test_start=298,
                cache=dict(origins=origins,
                           forecasts=np.full((len(origins), 5, 14), 5, dtype=np.float32),
                           baselines=np.full((len(origins), 8, 14), 6, dtype=np.float32)))


class ContextSensitivityTests(unittest.TestCase):
    def test_each_history_has_exact_length_and_only_visible_measurements(self):
        original = source()
        for length in (28, 56, 112):
            with self.subTest(length=length):
                model = CapturingForecaster()
                run, support = build_run(original, length, model)
                self.assertEqual(model.contexts.shape, (len(run["origins"]) * 5, length))
                for i, origin in enumerate(run["origins"]):
                    missing = model.contexts[i * 5 + 4]
                    calendar = np.arange(origin - length + 1, origin + 1)
                    observed = calendar % 3 == 0
                    np.testing.assert_array_equal(np.isfinite(missing), observed)
                    np.testing.assert_allclose(missing[observed], 5 + calendar[observed] / 100)
                    self.assertEqual(support[i]["n_visible"], int(observed.sum()))

    def test_permanently_hidden_values_do_not_affect_any_forecast_or_feedback(self):
        original = source()
        poisoned = dict(original, values=original["values"].copy())
        poisoned["values"][~original["mask"]] = np.nan
        expected, _ = build_run(original, 28, CapturingForecaster())
        actual, _ = build_run(poisoned, 28, CapturingForecaster())
        for key in bank.ARRAY_KEYS:
            np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)

    def test_unreleased_future_values_do_not_change_past_outputs(self):
        original = source()
        cutoff = 291
        poisoned = dict(original, values=original["values"].copy())
        poisoned["values"][original["days"] > cutoff] += 100
        expected, _ = build_run(original, 56, CapturingForecaster())
        actual, _ = build_run(poisoned, 56, CapturingForecaster())
        keep = expected["origins"] <= cutoff
        for key in bank.ARRAY_KEYS:
            np.testing.assert_array_equal(actual[key][keep], expected[key][keep], err_msg=key)

    def test_short_context_attrition_and_empty_run(self):
        original = source(days=[0, 100, 107, 114], origins=[114, 130, 150],
                          mask=[True, True, True, True])
        short, support = build_run(original, 28, CapturingForecaster())
        np.testing.assert_array_equal(short["origins"], [114])
        self.assertEqual([row["eligible"] for row in support], [True, False, False])
        long, _ = build_run(original, 56, CapturingForecaster())
        np.testing.assert_array_equal(long["origins"], [114, 130, 150])
        empty_source = source(days=[0, 100, 107, 114], origins=[150],
                              mask=[True, True, True, True])
        empty, support = build_run(empty_source, 28)
        self.assertEqual(empty["predictions"].shape, (0, len(bank.NAMES), 14))
        self.assertEqual(set(bank.ARRAY_KEYS) - empty.keys(), set())
        self.assertEqual(len(support), 1)
        self.assertFalse(support[0]["eligible"])

    def test_256_day_arrays_exactly_reproduce_original_bank(self):
        original = source()
        expected = bank._build_arrays(original, 14)
        actual, _ = build_run(original, 256)
        for key in bank.ARRAY_KEYS:
            np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)


if __name__ == "__main__":
    unittest.main()
