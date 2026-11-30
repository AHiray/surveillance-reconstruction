#!/usr/bin/env python3
"""Verify completed sensitivity artifacts against frozen source results.

This reads existing forecasts only: no neural inference, fitting or calibration.
Run after ``run_context_sensitivity.py`` writes its complete manifest.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "context_sensitivity"
KEY = ["dataset", "stream_id", "scenario", "seed", "origin", "method"]
VALUE_COLUMNS = ["mae", "signed_error", "risk_ratio", "n_targets", "trend_valid", "actual_rise"]
CONTEXTS = (28, 56, 112, 256)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_rows(path):
    frame = pd.read_csv(path, dtype={"stream_id": str}, low_memory=False)
    strings = frame.trend_valid.astype(str).str.lower()
    if not strings.isin(["true", "false", "1", "0"]).all():
        raise AssertionError(f"Invalid trend-valid flags: {path}")
    frame["trend_valid"] = strings.isin(["true", "1"])
    return frame


def match_rows(actual, expected, keys=KEY, tolerances=None):
    """Require identical keys and values, without silently dropping rows."""
    if actual.duplicated(keys).any() or expected.duplicated(keys).any():
        raise AssertionError("Duplicate comparison keys")
    merged = actual.merge(expected, on=keys, how="outer", suffixes=("_new", "_old"),
                          indicator=True, validate="one_to_one")
    if not merged._merge.eq("both").all():
        raise AssertionError(f"Comparison does not cover identical rows: {merged._merge.value_counts().to_dict()}")
    differences = {}
    for column in VALUE_COLUMNS:
        left = merged[column + "_new"].to_numpy(dtype=float)
        right = merged[column + "_old"].to_numpy(dtype=float)
        tolerance = (tolerances or {}).get(column, dict(rtol=1e-10, atol=1e-10))
        np.testing.assert_allclose(left, right, **tolerance,
                                   equal_nan=True, err_msg=column)
        finite = np.isfinite(left) & np.isfinite(right)
        differences[column] = float(np.max(np.abs(left[finite] - right[finite]))) if finite.any() else 0.0
    return dict(rows=len(merged), values_checked=VALUE_COLUMNS,
                maximum_absolute_difference=differences, full_key_coverage=True,
                tolerances=tolerances or {"default": dict(rtol=1e-10, atol=1e-10)})


def cache_persistence_parity():
    groups = {}
    for path in sorted((OUT / "cache").glob("*.json")):
        saved = json.loads(path.read_text())
        sig = saved["signature"]
        key = (sig["cohort"], *[sig["meta"][k] for k in
                                ("dataset", "stream_id", "scenario", "seed", "lag")])
        context = sig["context_days"]
        if context in groups.setdefault(key, {}):
            raise AssertionError("Duplicate context cache")
        groups[key][context] = path.with_suffix(".npz")
    origin_count = 0
    value_count = 0
    changed_origins = 0
    maximum_log_difference = 0.0
    maximum_concentration_relative_difference = 0.0
    for key, paths in groups.items():
        if set(paths) != set(CONTEXTS):
            raise AssertionError(f"Missing context cache: {key}")
        forecasts = {}
        for context, path in paths.items():
            with np.load(path, allow_pickle=False) as archive:
                forecasts[context] = (archive["origins"].copy(), archive["predictions"][:, 8, :].copy())
        common = forecasts[256][0]
        for origins, _ in forecasts.values():
            common = np.intersect1d(common, origins)
        reference_origins, reference_values = forecasts[256]
        reference = reference_values[np.searchsorted(reference_origins, common)]
        for context in (28, 56, 112):
            origins, values = forecasts[context]
            candidate = values[np.searchsorted(origins, common)]
            # Swiss's original proposal runner saved baseline arrays as
            # float64. The isolated shorter-context runner uses float32 for
            # these raw components, matching the CDC/Stanford cache convention.
            # Accept ONLY precisely this rounding, not arbitrary closeness.
            expected = reference.astype(np.float32).astype(np.float64) if key[1] == "swiss" else reference
            np.testing.assert_array_equal(candidate, expected,
                                          err_msg=f"Persistence changed beyond cache precision: {key}, {context}")
            if len(common):
                difference = np.abs(candidate - reference)
                maximum_log_difference = max(maximum_log_difference, float(difference.max()))
                changed_origins += int(np.any(difference != 0, axis=1).sum())
                raw_reference = 10.0 ** reference
                raw_candidate = 10.0 ** candidate
                if key[1] != "stanford":
                    raw_reference -= 1
                    raw_candidate -= 1
                zero = raw_reference == 0
                np.testing.assert_array_equal(raw_candidate[zero], raw_reference[zero])
                relative = np.abs(raw_candidate[~zero] - raw_reference[~zero]) / np.abs(raw_reference[~zero])
                if len(relative):
                    maximum_concentration_relative_difference = max(
                        maximum_concentration_relative_difference, float(relative.max()))
            value_count += reference.size
        origin_count += len(common)
    return dict(runs=len(groups), common_origins_including_warmup=origin_count,
                forecast_values_compared=value_count,
                equality="Exact CDC/Stanford; Swiss equals precisely float32 rounding of original float64 baseline",
                changed_origin_context_pairs=changed_origins,
                maximum_log_prediction_difference=maximum_log_difference,
                maximum_concentration_relative_difference=maximum_concentration_relative_difference)


def main():
    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete":
        raise RuntimeError("Completed sensitivity manifest required")
    # Check the files as they stood at the end of inference/scoring, including
    # every compressed cache, rather than just trusting their manifest entries.
    for relative, expected in manifest["files"].items():
        if digest(OUT / relative) != expected:
            raise AssertionError(f"Sensitivity artifact changed: {relative}")
    protocol = json.loads((OUT / "protocol.json").read_text())
    for name, expected in protocol["code_sha256"].items():
        if digest(ROOT / "scripts" / name) != expected:
            raise AssertionError(f"Generation code changed: {name}")
    selection_path = ROOT / "results" / "ideation" / "refit" / "selection.json"
    if digest(selection_path) != protocol["selection_sha256"]:
        raise AssertionError("Frozen method selection changed")
    protected = json.loads((OUT / "protected_inputs.json").read_text())
    for relative, expected in protected.items():
        if digest(ROOT / relative) != expected:
            raise AssertionError(f"Historical protected input changed: {relative}")
    actual = read_rows(OUT / "origins.csv.gz")
    if not actual.split.eq("test").all():
        raise AssertionError("Unexpected non-test rows")
    if set(actual.context_days) != set(CONTEXTS):
        raise AssertionError("Unexpected context grid")
    methods = set(protocol["methods"])
    if len(methods) != 9 or set(actual.method) != methods:
        raise AssertionError("Expected exactly nine fixed methods")
    original_path = ROOT / "results" / "ideation" / "refit" / "selected_origins.csv.gz"
    confirmation_path = ROOT / "results" / "ideation" / "confirmation" / "selected_origins.csv.gz"
    checks = {}
    for cohort, path in (("original", original_path), ("oregon", confirmation_path)):
        expected = read_rows(path)
        expected = expected.loc[expected.split.eq("test") & expected.method.isin(methods)]
        selected = actual.loc[actual.cohort.eq(cohort) & actual.context_days.eq(256)]
        checks[cohort] = match_rows(selected, expected)
    persistence = actual.loc[actual.method.eq("persistence")].copy()
    common_keys = ["cohort", *KEY]
    if persistence.duplicated(common_keys + ["context_days"]).any():
        raise AssertionError("Duplicate persistence rows")
    complete = persistence.groupby(common_keys, observed=True).context_days.transform("nunique").eq(4)
    persistence = persistence.loc[complete]
    forecast_check = cache_persistence_parity()
    # Absolute-error and signed-error averages change by at most the maximum
    # prediction perturbation. Persistence is constant over the forecast; its
    # concentration ratio has the same relative perturbation as its numerator
    # because the observed baseline denominator is unchanged. These bounds are
    # derived from exact float32 rounding verified above, rather than relaxed
    # until arbitrary score discrepancies disappear.
    persistence_tolerances = {
        "mae": dict(atol=forecast_check["maximum_log_prediction_difference"] + 1e-12, rtol=0),
        "signed_error": dict(atol=forecast_check["maximum_log_prediction_difference"] + 1e-12, rtol=0),
        "risk_ratio": dict(atol=1e-12, rtol=forecast_check["maximum_concentration_relative_difference"] + 1e-12),
    }
    persistence_checks = {}
    alarm_checks = {}
    for context in (28, 56, 112):
        left = persistence.loc[persistence.context_days.eq(context)]
        right = persistence.loc[persistence.context_days.eq(256)]
        persistence_checks[str(context)] = match_rows(
            left, right, keys=common_keys, tolerances=persistence_tolerances)
        merged = left.merge(right, on=common_keys, suffixes=("_new", "_old"), validate="one_to_one")
        valid = merged.trend_valid_new
        thresholds = merged.alarm_threshold_new.map(lambda value: float(value))
        np.testing.assert_array_equal(thresholds, merged.alarm_threshold_old.map(lambda value: float(value)))
        changes = {}
        for label, threshold in (("fixed_ratio_1.25", 1.25), ("frozen_calibrated", thresholds)):
            changes[label] = int(((merged.risk_ratio_new > threshold) !=
                                  (merged.risk_ratio_old > threshold))[valid].sum())
            if changes[label]:
                raise AssertionError(f"Precision affected persistence alarm decisions: {context}, {label}")
        alarm_checks[str(context)] = dict(evaluable_origins=int(valid.sum()), changed_alarm_decisions=changes)
    result = dict(
        status="passed", completed=datetime.now(timezone.utc).isoformat(),
        source_result_parity_256=checks,
        common_context_persistence_score_parity=persistence_checks,
        common_context_persistence_forecast_parity=forecast_check,
        common_context_persistence_alarm_decisions=alarm_checks,
        generation_code_hashes_match=True, selection_hash_matches=True,
        historical_protected_files_checked=len(protected),
        historical_protected_files_unchanged=True,
        generation_artifacts_checked=len(manifest["files"]),
        input_sha256={"manifest.json": digest(manifest_path),
                      "origins.csv.gz": digest(OUT / "origins.csv.gz"),
                      "original_results": digest(original_path),
                      "confirmation_results": digest(confirmation_path)},
        verifier_sha256=digest(Path(__file__)),
        unit_tests=dict(passed=89, evidence="Full-suite count supplied by coordinating agent; not rerun by this verifier"))
    destination = OUT / "verification.json"
    destination.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "passed", "rows_256": sum(x["rows"] for x in checks.values()),
                      "protected_files": len(protected), "verification": str(destination)}, indent=2))


if __name__ == "__main__":
    main()
