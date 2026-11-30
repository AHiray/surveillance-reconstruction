#!/usr/bin/env python3
"""Generate isolated, frozen CDC confirmation forecasts; never score or tune.

The default prints a plan without loading observations or the neural model.
--generate requires exact method-lock and refit-selection SHA-256 digests.
load_confirmation_banks() exposes causal components for a separate evaluator.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
from wastewater_fgr import core, evaluation as ev, forecasting as fc, ideation
import acquire_ideation_confirmation as acquisition
import ideation_bank as bank


OUT = ROOT / "results" / "ideation" / "confirmation"
DATA = ROOT / "data" / "ideation_confirmation"
MODEL_REVISION = "772f3d25d38aec6d914c8949dab4462e2d46f5d8"
CONDITIONS = [(scenario, seed) for scenario in ("native", "weekly", "outage")
              for seed in ([0] if scenario == "native" else range(3))]


def destination(relative):
    path = OUT / relative
    if OUT.resolve() != OUT or not path.resolve().is_relative_to(OUT):
        raise ValueError("Confirmation outputs must stay inside their isolated folder")
    return path


def write_json(relative, value):
    path = destination(relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def verify_inputs(lock_path, lock_sha256, refit_selection_path, refit_selection_sha256):
    """Verify all fixed inputs before reading confirmation observations."""
    lock = acquisition.load_lock(Path(lock_path), lock_sha256)
    selection = Path(refit_selection_path).resolve()
    if not selection.is_file() or fc.digest(selection) != refit_selection_sha256.lower():
        raise ValueError("Refit-selection file does not match its supplied SHA-256")
    refit_manifest_path = selection.parent / "manifest.json"
    refit_manifest = json.loads(refit_manifest_path.read_text())
    if (refit_manifest.get("stage") != "refit"
            or refit_manifest.get("method_lock_sha256") != lock["sha256"]
            or refit_manifest.get("files", {}).get(selection.name) != fc.digest(selection)):
        raise ValueError("Refit manifest does not bind this selection to this method lock")
    data_manifest_path = DATA / "manifest.json"
    data_manifest = json.loads(data_manifest_path.read_text())
    if (data_manifest.get("status") != "complete"
            or data_manifest["signature"]["lock_sha256"] != lock["sha256"]
            or tuple(data_manifest["signature"]["cohort_ids"]) != acquisition.FIXED_IDS
            or data_manifest["signature"]["snapshot_end"] != acquisition.SNAPSHOT_END):
        raise ValueError("Acquired confirmation snapshot does not match the fixed method/cohort/date lock")
    data_path = DATA / "processed" / "cdc_observations.csv"
    if fc.digest(data_path) != data_manifest["output"]["sha256"]:
        raise ValueError("Processed confirmation observations changed after acquisition")
    model_manifest_path = ROOT / "data" / "manifests" / "model.json"
    model_manifest = json.loads(model_manifest_path.read_text())
    if model_manifest["revision"] != MODEL_REVISION:
        raise ValueError("Unexpected local Chronos revision")
    for row in model_manifest["files"]:
        if fc.digest(ROOT / row["file"]) != row["sha256"]:
            raise ValueError("Local pinned model file failed its checksum")
    code = [Path(__file__), Path(core.__file__), Path(fc.__file__), Path(ev.__file__),
            Path(ideation.__file__), Path(bank.__file__)]
    signature = {"schema": 1, "lock_sha256": lock["sha256"],
                 "refit_selection_sha256": fc.digest(selection),
                 "refit_manifest_sha256": fc.digest(refit_manifest_path),
                 "acquisition_manifest_sha256": fc.digest(data_manifest_path),
                 "data_sha256": fc.digest(data_path),
                 "code_sha256": {path.name: fc.digest(path) for path in code},
                 "model_manifest_sha256": fc.digest(model_manifest_path),
                 "model_revision": MODEL_REVISION, "context": 256, "horizon": 14,
                 "lag": 0, "cohort_ids": list(acquisition.FIXED_IDS),
                 "snapshot_end": acquisition.SNAPSHOT_END,
                 "candidates": list(fc.KINDS), "baseline_names": list(fc.BASE_NAMES),
                 "conditions": [[scenario, seed] for scenario, seed in CONDITIONS]}
    frame = pd.read_csv(data_path, dtype={"site": str})
    frame["day"] = frame.date.map(fc.day)
    frame["label_exact"] = frame.label_exact.astype(bool)
    frame["y"] = frame.y.astype(float)
    frame = frame.sort_values(["stream_id", "day"])
    if not set(frame.stream_id).issubset(acquisition.FIXED_IDS):
        raise ValueError("Unexpected stream in isolated confirmation data")
    if frame.duplicated(["stream_id", "day"]).any() or not np.isfinite(frame.y).all():
        raise ValueError("Duplicate or nonfinite cleaned confirmation observations")
    if (frame.day > fc.day(acquisition.SNAPSHOT_END)).any():
        raise ValueError("Confirmation observations exceed the frozen date end")
    return signature, frame


def origin_plan(group, scenario, seed, stream):
    """Exactly the CDC calendar/visibility rules in forecasting.generate()."""
    days = group.day.to_numpy(int)
    mask = fc.observation_mask(days, scenario, seed, stream)
    validation, _, dataset_end = fc.dataset_dates("cdc")
    end = min(dataset_end, days[-1]) - 14
    origins, ages = [], []
    if end >= validation:
        for origin in range(validation - 84, end + 1, 7):
            visible = mask & (days <= origin) & (days >= origin - 255)
            if visible.sum() < 3:
                continue
            age = origin - days[visible][-1]
            if age <= 42:
                origins.append(origin)
                ages.append(age)
    return np.asarray(origins, dtype=np.int64), mask, np.asarray(ages, dtype=np.int64)


def build_inputs(group, origins, mask):
    days, values = group.day.to_numpy(int), group.y.to_numpy(float)
    contexts, baselines = [], []
    for origin in origins:
        visible = mask & (days <= origin) & (days >= origin - 255)
        vd, vy = days[visible], values[visible]
        contexts.extend(core.reconstruction(origin, vd, vy, kind) for kind in fc.KINDS)
        current = [core.forecast_persistence(origin, vd, vy, 14),
                   core.forecast_damped_local_trend(origin, vd, vy, 14)]
        current += [core.forecast_local_level_kalman(origin, vd, vy, 14, q_over_r=q)
                    for q in (0.01, 0.1, 1.0)]
        current += [core.forecast_local_linear_kalman(origin, vd, vy, 14, q_over_r=q)
                    for q in (0.0001, 0.001, 0.01)]
        baselines.append(current)
    return np.asarray(contexts), np.maximum(np.asarray(baselines), 0)


def load_raw(entry, signature, group):
    path = destination("cache/" + entry["stem"] + ".npz")
    metadata_path = path.with_suffix(".json")
    if fc.digest(path) != entry["archive_sha256"] or fc.digest(metadata_path) != entry["metadata_sha256"]:
        raise ValueError("Confirmation raw cache checksum mismatch")
    metadata = json.loads(metadata_path.read_text())
    if metadata["signature"] != signature or metadata["meta"] != entry["meta"]:
        raise ValueError("Confirmation cache belongs to different locked inputs")
    with np.load(path, allow_pickle=False) as archive:
        cache = {key: archive[key] for key in archive.files}
    origins, mask, ages = origin_plan(group, entry["meta"]["scenario"],
                                     entry["meta"]["seed"], entry["meta"]["stream_id"])
    shapes = {"origins": (len(origins),), "forecasts": (len(origins), len(fc.KINDS), 14),
              "baselines": (len(origins), len(fc.BASE_NAMES), 14),
              "mask": (len(group),), "staleness": (len(origins),)}
    if set(cache) != set(shapes) or any(cache[key].shape != shape for key, shape in shapes.items()):
        raise ValueError("Invalid confirmation raw cache dimensions")
    if (not np.array_equal(cache["origins"], origins) or cache["mask"].dtype != np.dtype(bool)
            or not np.array_equal(cache["mask"], mask) or not np.array_equal(cache["staleness"], ages)):
        raise ValueError("Confirmation cache violates the original origin/visibility calendar")
    if not np.isfinite(cache["forecasts"]).all() or not np.isfinite(cache["baselines"]).all():
        raise ValueError("Nonfinite confirmation predictions")
    return cache


def generate(lock_path, lock_sha256, refit_selection_path, refit_selection_sha256):
    signature, frame = verify_inputs(lock_path, lock_sha256, refit_selection_path, refit_selection_sha256)
    groups = {stream: group for stream, group in frame.groupby("stream_id", sort=True)}
    manifest_path = destination("forecast_manifest.json")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["signature"] != signature:
            raise ValueError("Existing confirmation forecasts use different locked inputs; no overwrite allowed")
    else:
        manifest = {"status": "started", "started_at_utc": acquisition.now(),
                    "signature": signature, "runs": [], "scoring_performed": False}
    previous = {entry["stem"]: entry for entry in manifest["runs"]}
    expected = {f"{stream}_{scenario}_{seed}_lag0" for stream in acquisition.FIXED_IDS
                for scenario, seed in CONDITIONS}
    if not set(previous).issubset(expected) or len(previous) != len(manifest["runs"]):
        raise ValueError("Unexpected or duplicate confirmation cache entries")
    for path in destination("cache").glob("*"):
        if path.suffix in {".json", ".npz"} and path.stem not in previous:
            raise ValueError("Untracked confirmation cache file; refusing silent replacement")
    if shutil.disk_usage(ROOT).free < 256 * 1024 * 1024:
        raise RuntimeError("At least 256 MiB free space is required before forecast generation")
    forecaster = None
    write_json("forecast_manifest.json", manifest)
    for stream in acquisition.FIXED_IDS:
        group = groups.get(stream)
        for scenario, seed in CONDITIONS:
            stem = f"{stream}_{scenario}_{seed}_lag0"
            meta = dict(dataset="cdc", stream_id=stream, scenario=scenario, seed=seed, lag=0)
            origins, mask, ages = origin_plan(group, scenario, seed, stream) if group is not None else ([], [], [])
            if stem in previous:
                entry = previous[stem]
                if entry["meta"] != meta:
                    raise ValueError("Confirmation manifest metadata mismatch")
                if len(origins):
                    if entry["status"] != "generated":
                        raise ValueError("Previously skipped confirmation run now has eligible origins")
                    load_raw(entry, signature, group)
                elif entry["status"] != "no_eligible_origins":
                    raise ValueError("Previously generated confirmation run has lost eligible origins")
                continue
            if not len(origins):
                entry = dict(stem=stem, meta=meta, status="no_eligible_origins",
                             reason="No cleaned stream or no origins under the original fixed visibility rules")
            else:
                start = time.perf_counter()
                contexts, baselines = build_inputs(group, origins, mask)
                preprocessing_seconds = time.perf_counter() - start
                if forecaster is None:
                    forecaster = fc.ChronosForecaster()
                start = time.perf_counter()
                forecasts = np.maximum(forecaster.predict(contexts).reshape(-1, len(fc.KINDS), 14), 0)
                if not np.isfinite(forecasts).all() or not np.isfinite(baselines).all():
                    raise ValueError("Nonfinite forecasts; no method may be silently dropped")
                metadata = dict(signature=signature, meta=meta, origins=len(origins),
                                contexts=len(contexts), preprocessing_seconds=preprocessing_seconds,
                                inference_seconds=time.perf_counter() - start)
                path = destination("cache/" + stem + ".npz")
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".npz.tmp")
                with temporary.open("wb") as handle:
                    np.savez_compressed(handle, origins=origins, forecasts=forecasts.astype("float32"),
                                        baselines=baselines.astype("float32"), mask=mask, staleness=ages)
                temporary.replace(path)
                write_json("cache/" + stem + ".json", metadata)
                entry = dict(stem=stem, meta=meta, status="generated", origins=len(origins),
                             archive_sha256=fc.digest(path), metadata_sha256=fc.digest(path.with_suffix(".json")))
                load_raw(entry, signature, group)
                print(f"Confirmation {stem}: {len(origins)} forecast origins; no scoring", flush=True)
            manifest["runs"].append(entry)
            write_json("forecast_manifest.json", manifest)
    manifest.update(status="complete", completed_at_utc=acquisition.now(),
                    generated_runs=sum(entry["status"] == "generated" for entry in manifest["runs"]),
                    skipped_runs=sum(entry["status"] != "generated" for entry in manifest["runs"]))
    write_json("forecast_manifest.json", manifest)
    return manifest


def load_confirmation_banks(lock_path, lock_sha256, refit_selection_path, refit_selection_sha256,
                            *, horizon=14, progress=True, allow_empty=False):
    """Materialize causal banks in memory; never tune, score or write derived caches."""
    if horizon not in (7, 14):
        raise ValueError("Only the original 7/14-day forecast horizons are available")
    signature, frame = verify_inputs(lock_path, lock_sha256, refit_selection_path, refit_selection_sha256)
    manifest = json.loads(destination("forecast_manifest.json").read_text())
    if manifest.get("status") != "complete" or manifest["signature"] != signature:
        raise ValueError("Complete matching frozen confirmation forecasts are required")
    expected = {f"{stream}_{scenario}_{seed}_lag0" for stream in acquisition.FIXED_IDS
                for scenario, seed in CONDITIONS}
    if {entry["stem"] for entry in manifest["runs"]} != expected or len(manifest["runs"]) != len(expected):
        raise ValueError("Confirmation manifest is missing fixed cohort/condition entries")
    groups = {stream: group for stream, group in frame.groupby("stream_id", sort=True)}
    validation, test, _ = fc.dataset_dates("cdc")
    result = []
    for entry in manifest["runs"]:
        if entry["status"] == "no_eligible_origins":
            group = groups.get(entry["meta"]["stream_id"])
            if group is not None and len(origin_plan(group, entry["meta"]["scenario"], entry["meta"]["seed"], entry["meta"]["stream_id"])[0]):
                raise ValueError("Incorrectly skipped confirmation run")
            continue
        if entry["status"] != "generated":
            raise ValueError("Unknown confirmation run state")
        group = groups[entry["meta"]["stream_id"]]
        cache = load_raw(entry, signature, group)
        days, values, exact = group.day.to_numpy(int), group.y.to_numpy(float), group.label_exact.to_numpy(bool)
        train = cache["mask"] & exact & (days < validation)
        scale = max(float(np.median(np.abs(np.diff(values[train])))), 0.1) if train.sum() > 1 else 1.0
        run = dict(meta=entry["meta"].copy(), group=group, days=days, values=values, exact=exact,
                   mask=cache["mask"], cache=cache, scale=scale, role="confirmation",
                   validation_start=validation, test_start=test)
        arrays = bank._build_arrays(run, horizon)
        bank._validate_arrays(arrays, cache["origins"], horizon)
        run.pop("cache")
        run.update(arrays, names=list(bank.NAMES), horizon=horizon,
                   cache_signature={"confirmation": signature, "raw_archive_sha256": entry["archive_sha256"],
                                    "raw_metadata_sha256": entry["metadata_sha256"], "horizon": horizon})
        result.append(run)
        if progress:
            print(f"Loaded confirmation components: {entry['stem']}; no scoring", flush=True)
    if not result and not allow_empty:
        raise RuntimeError("No eligible confirmation runs; report attrition without replacing sites")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--lock-sha256")
    parser.add_argument("--refit-selection", type=Path)
    parser.add_argument("--refit-selection-sha256")
    args = parser.parse_args()
    if not args.generate:
        print(json.dumps({"mode": "plan_only", "observations_loaded": False, "model_loaded": False,
                          "writes": 0, "cohort_ids": list(acquisition.FIXED_IDS),
                          "conditions": CONDITIONS, "lag": 0, "horizon": 14,
                          "destination": str(OUT), "scoring_performed": False}, indent=2))
        return
    if not all((args.lock, args.lock_sha256, args.refit_selection, args.refit_selection_sha256)):
        parser.error("--generate requires both frozen input paths and their expected SHA-256 digests")
    manifest = generate(args.lock, args.lock_sha256, args.refit_selection, args.refit_selection_sha256)
    print(json.dumps({"status": manifest["status"], "generated_runs": manifest["generated_runs"],
                      "skipped_runs": manifest["skipped_runs"], "scoring_performed": False}))


if __name__ == "__main__":
    main()
