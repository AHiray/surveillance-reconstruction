"""Synthetic isolation, calendar parity, and frozen confirmation-scoring checks."""
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import acquire_ideation_confirmation as acquisition
import run_ideation_confirmation as generation
import score_ideation_confirmation as scoring


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixed_entries():
    return [dict(stem=f"{stream}_{scenario}_{seed}_lag0", status="no_eligible_origins",
                 reason="No cleaned stream or eligible forecast origins",
                 meta=dict(dataset="cdc", stream_id=stream, scenario=scenario, seed=seed, lag=0))
            for stream in acquisition.FIXED_IDS for scenario, seed in generation.CONDITIONS]


class AcquisitionBoundaryTests(unittest.TestCase):
    def test_lock_digest_cohort_and_date_are_required(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            metadata, lock = root / "metadata.json", root / "lock.json"
            save_json(metadata, {})
            contents = {"confirmation": {"cohort_ids": list(acquisition.FIXED_IDS),
                                         "snapshot_end": acquisition.SNAPSHOT_END}}
            save_json(lock, contents)
            with mock.patch.object(acquisition, "METADATA", metadata):
                actual = acquisition.load_lock(lock, acquisition.cdc.sha256(lock))
                self.assertEqual(actual["contents"], contents)
                with self.assertRaises(ValueError):
                    acquisition.load_lock(lock, "0" * 64)
                contents["confirmation"]["cohort_ids"] = list(reversed(acquisition.FIXED_IDS))
                save_json(lock, contents)
                with self.assertRaises(ValueError):
                    acquisition.load_lock(lock, acquisition.cdc.sha256(lock))

    def test_response_cannot_cross_assay_or_date_boundary(self):
        stream = {key: "synthetic" for key in acquisition.cdc.GROUP_KEYS}
        row = dict(stream, sample_location="wwtp", sample_collect_date="2026-10-27")
        acquisition.validate_raw([row], stream)
        for changed in (dict(row, sample_collect_date="2026-10-28"),
                        dict(row, pcr_type="changed_assay"), dict(row, sample_location="other")):
            with self.assertRaises(ValueError):
                acquisition.validate_raw([changed], stream)


class GenerationParityTests(unittest.TestCase):
    def test_original_calendar_arrays_causality_resume_and_integrity(self):
        dates = pd.date_range("2023-09-01", "2024-02-20", freq="3D")
        frame = pd.DataFrame(dict(stream_id=acquisition.FIXED_IDS[0], site="1738",
                                  date=dates.strftime("%Y-%m-%d"),
                                  y=2 + np.sin(np.arange(len(dates)) / 5), label_exact=True))
        frame["concentration"] = 10 ** frame.y - 1
        frame["censor_lower"] = frame.concentration
        frame["censor_upper"] = frame.concentration
        frame["day"] = frame.date.map(generation.fc.day)
        calls = []

        class FakeForecaster:
            def predict(self, contexts):
                calls.append(len(contexts))
                return np.repeat(np.nanmedian(contexts, axis=1)[:, None], 14, axis=1)

        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            root = Path(folder).resolve()
            stack.enter_context(mock.patch.object(generation, "ROOT", root))
            stack.enter_context(mock.patch.object(generation, "OUT", root / "results/ideation/confirmation"))
            stack.enter_context(mock.patch.object(generation, "verify_inputs", return_value=({"test": "fixed"}, frame)))
            stack.enter_context(mock.patch.object(generation.fc, "ChronosForecaster", FakeForecaster))
            stack.enter_context(redirect_stdout(io.StringIO()))
            args = ("unused-lock", "unused-digest", "unused-selection", "unused-digest")
            manifest = generation.generate(*args)
            self.assertEqual((manifest["generated_runs"], manifest["skipped_runs"]), (7, 63))
            self.assertEqual(len(calls), 7)
            generation.generate(*args)
            self.assertEqual(len(calls), 7, "Resume must reuse verified raw caches")
            banks = generation.load_confirmation_banks(*args, progress=False)
            self.assertEqual(len(banks), 7)
            self.assertTrue(all(run["role"] == "confirmation" for run in banks))
            self.assertTrue(all(run["meta"]["dataset"] == "cdc" for run in banks))
            original_data = root / "data/processed/cdc_observations.csv"
            original_data.parent.mkdir(parents=True)
            frame.drop(columns="day").to_csv(original_data, index=False)
            with mock.patch.object(generation.fc, "ROOT", root):
                generation.fc.generate("cdc", lag=0)
            for entry in manifest["runs"]:
                if entry["status"] != "generated":
                    continue
                path = generation.OUT / "cache" / (entry["stem"] + ".npz")
                original = root / "results/cache/cdc" / path.name
                with np.load(path) as actual, np.load(original) as expected:
                    self.assertEqual(set(actual.files), set(expected.files))
                    for key in actual.files:
                        np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)
            origins, mask, _ = generation.origin_plan(frame, "native", 0, acquisition.FIXED_IDS[0])
            before = generation.build_inputs(frame, origins[:1], mask)
            poisoned = frame.copy()
            poisoned.loc[poisoned.day > origins[0], "y"] += 100
            after = generation.build_inputs(poisoned, origins[:1], mask)
            for first, second in zip(before, after):
                np.testing.assert_array_equal(first, second)
            entry = next(row for row in manifest["runs"] if row["status"] == "generated")
            path = generation.OUT / "cache" / (entry["stem"] + ".npz")
            path.write_bytes(path.read_bytes() + b"corrupted")
            with self.assertRaises(ValueError):
                generation.load_confirmation_banks(*args, progress=False)

    def test_all_skipped_runs_can_be_reported_without_replacement(self):
        frame = pd.DataFrame(columns=["stream_id", "day", "y", "label_exact"])
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            out = Path(folder).resolve()
            stack.enter_context(mock.patch.object(generation, "OUT", out))
            stack.enter_context(mock.patch.object(generation, "verify_inputs", return_value=({}, frame)))
            save_json(out / "forecast_manifest.json", dict(status="complete", signature={}, runs=fixed_entries()))
            args = ("unused", "unused", "unused", "unused")
            self.assertEqual(generation.load_confirmation_banks(*args, allow_empty=True), [])
            with self.assertRaises(RuntimeError):
                generation.load_confirmation_banks(*args)


class ScoringBoundaryTests(unittest.TestCase):
    def run_fixture(self, *, exact=True, no_runs=False):
        experiment = scoring.experiment
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        out = root / "confirmation"
        out.mkdir()
        lock = dict(confirmation_methods=["persistence"],
                    confirmation={"cohort_ids": list(acquisition.FIXED_IDS)},
                    inputs={"driver": experiment.fc.digest(ROOT / "scripts/run_ideation.py"),
                            "methods": experiment.fc.digest(ROOT / "src/wastewater_fgr/ideation.py"),
                            "config": experiment.fc.digest(experiment.CONFIG_PATH)})
        save_json(root / "method_lock.json", lock)
        selected = {f"cdc|{scenario}": {"persistence": {
            "parameters": {"q": 0.1}, "calibration": {"threshold": "infinity", "available": True}}}
                    for scenario in ("native", "weekly", "outage")}
        save_json(root / "refit/selection.json", selected)
        entries = fixed_entries()
        if not no_runs:
            entries[0]["status"] = "generated"
            entries[0].pop("reason")
        save_json(out / "forecast_manifest.json", {"runs": entries})
        origins = np.array([experiment.fc.day(day) for day in ("2024-12-10", "2025-01-10", "2025-01-17")])
        days = np.array([experiment.fc.day(day) for day in
                         ("2025-01-05", "2025-01-11", "2025-01-14", "2025-01-18",
                          "2025-01-21", "2025-01-25", "2025-01-28", "2025-02-01")])
        run = dict(meta=entries[0]["meta"], role="confirmation", origins=origins,
                   predictions=np.full((3, len(generation.bank.NAMES), 14), 2.2),
                   names=list(generation.bank.NAMES), days=days, values=np.full(len(days), 2.),
                   exact=np.full(len(days), exact), mask=np.ones(len(days), dtype=bool),
                   validation_start=experiment.fc.day("2024-01-01"),
                   test_start=experiment.fc.day("2025-01-01"), scale=0.1,
                   n_backtests=np.array([1, 2, 3]), n_unique=np.array([1, 2, 3]),
                   feedback_age=np.ones(3), sample_age=np.ones(3),
                   extra_provenance_column="must not affect scoring")
        return root, out, selected, ([] if no_runs else [run])

    def test_scoring_uses_frozen_parameters_thresholds_and_test_only(self):
        root, out, selected, runs = self.run_fixture()
        experiment = scoring.experiment
        original_predict = experiment.predict
        seen = []

        def inspect_predict(run, method, parameters):
            self.assertTrue((run["origins"] >= run["test_start"]).all())
            self.assertEqual(parameters, {"q": 0.1})
            seen.append(method)
            return original_predict(run, method, parameters)

        with mock.patch.object(experiment, "OUT", root), \
                mock.patch.object(scoring, "load_confirmation_banks", return_value=runs) as loader, \
                mock.patch.object(experiment, "predict", side_effect=inspect_predict), \
                mock.patch.object(experiment, "calibrate", side_effect=AssertionError("No calibration allowed")), \
                mock.patch.object(experiment, "fit_rows", side_effect=AssertionError("No fitting allowed")), \
                redirect_stdout(io.StringIO()):
            scoring.main()
            self.assertTrue(loader.call_args.kwargs["allow_empty"])
            with self.assertRaises(FileExistsError):
                scoring.main()
        self.assertEqual(seen, ["persistence"])
        support = pd.read_csv(out / "support.csv")
        self.assertEqual((len(support), support.stream_id.nunique()), (70, 10))
        self.assertEqual(int(support.scored_origins.sum()), 2)
        scored = pd.read_csv(out / "selected_origins.csv.gz")
        self.assertEqual(set(scored.split), {"test"})
        summary = pd.read_csv(out / "summary.csv", dtype={"threshold": str})
        self.assertEqual(summary.iloc[0].threshold, "infinity")
        self.assertEqual(summary.iloc[0].cal_fpr, 0)
        self.assertEqual(summary.iloc[0].raw_fpr, 1)
        self.assertEqual(json.loads((out / "selection.json").read_text()), selected)

    def test_zero_support_records_all_fixed_sites_without_metrics(self):
        for no_runs in (False, True):
            with self.subTest(no_runs=no_runs):
                root, out, _, runs = self.run_fixture(exact=False, no_runs=no_runs)
                with mock.patch.object(scoring.experiment, "OUT", root), \
                        mock.patch.object(scoring, "load_confirmation_banks", return_value=runs), \
                        redirect_stdout(io.StringIO()):
                    scoring.main()
                manifest = json.loads((out / "manifest.json").read_text())
                self.assertEqual(manifest["status"], "no_eligible_data")
                self.assertEqual((manifest["fixed_sites"], manifest["fixed_conditions"]), (10, 70))
                support = pd.read_csv(out / "support.csv")
                self.assertEqual((len(support), support.stream_id.nunique()), (70, 10))
                self.assertEqual(int(support.scored_origins.sum()), 0)
                self.assertTrue(support.reason.notna().all())
                self.assertTrue(pd.read_csv(out / "selected_origins.csv.gz").empty)
                self.assertTrue(pd.read_csv(out / "summary.csv").empty)


if __name__ == "__main__":
    unittest.main()
