"""Build small, causal component banks from existing frozen forecast caches.

No neural model is loaded or called. Original caches are read-only; derived
archives contain forecasts, mature historical feedback and issuance-time
features, never evaluator labels or future-window scores. ``load_banks`` joins
the processed observations back into its returned run dictionaries so a
separate caller can perform development selection and retrospective scoring.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wastewater_fgr import core, evaluation as ev, forecasting as fc, ideation


NAMES = (
    "chronos_locf", "chronos_linear", "chronos_smooth", "chronos_local_trend",
    "chronos_missing", "kalman_0.01", "kalman_0.1", "kalman_1",
    "persistence", "median_7", "median_14", "median_28", "damped_trend",
    "trend_plain", "trend_robust",
)
CACHE_DIR = ROOT / "results" / "ideation" / "cache"
SCHEMA = 1
ARRAY_KEYS = (
    "origins", "predictions", "feedback_loss_origin", "feedback_loss_date",
    "feedback_residual_date", "n_backtests", "n_unique", "feedback_age",
    "sample_age", "n_recent28", "censored_fraction28",
)


def _arguments(datasets, lag, horizon):
    if isinstance(datasets, str):
        datasets = (datasets,)
    datasets = tuple(datasets)
    if not datasets or len(set(datasets)) != len(datasets):
        raise ValueError("datasets must be a nonempty sequence without duplicates")
    if any(dataset not in {"cdc", "stanford", "swiss"} for dataset in datasets):
        raise ValueError("datasets must be cdc, stanford and/or swiss")
    lag = core._integer(lag, "lag", 0)
    horizon = core._integer(horizon, "horizon", 1)
    if lag not in (0, 2, 7) or horizon not in (7, 14):
        raise ValueError("existing caches support lags 0/2/7 and horizons 7/14")
    return datasets, lag, horizon


def _raw_path(meta):
    stem = f"{meta['stream_id']}_{meta['scenario']}_{meta['seed']}_lag{meta['lag']}"
    directory = (ROOT / "results" / "proposal_run" / "cache" if meta["dataset"] == "swiss"
                 else ROOT / "results" / "cache" / meta["dataset"])
    return directory / (stem + ".npz")


def _swiss_runs(lag):
    """Read and verify Swiss caches without importing its generating runner."""
    from wastewater_fgr import flow

    config_path = ROOT / "configs" / "proposal_run.json"
    config = json.loads(config_path.read_text())
    frame = fc.load_dataset("swiss")
    groups = {stream: group for stream, group in frame.groupby("stream_id", sort=True)}
    roles = fc.site_roles(frame)
    validation = fc.day(config["swiss_validation_start"])
    test = fc.day(config["swiss_test_start"])
    expected_data = fc.digest(ROOT / "data" / "processed" / "swiss_observations.csv")
    source_files = [ROOT / "scripts" / "run_proposal.py", Path(core.__file__),
                    Path(fc.__file__), Path(flow.__file__)]
    expected_code = {path.name: fc.digest(path) for path in source_files}
    for metadata_path in sorted((ROOT / "results" / "proposal_run" / "cache").glob("*.json")):
        saved = json.loads(metadata_path.read_text())
        if saved.get("dataset") != "swiss" or saved.get("lag") != lag:
            continue
        if saved.get("config") != config or saved.get("data") != expected_data:
            raise ValueError(f"Stale Swiss cache data/config: {metadata_path}")
        source_code = {Path(path).name: digest for path, digest in saved.get("code", {}).items()}
        if source_code != expected_code:
            raise ValueError(f"Stale Swiss source-code signature: {metadata_path}")
        if saved.get("candidates") != fc.KINDS + ["flow_linear"]:
            raise ValueError(f"Unexpected Swiss candidate order: {metadata_path}")
        meta = {key: saved[key] for key in ("dataset", "stream_id", "scenario", "seed", "lag")}
        if metadata_path.with_suffix(".npz") != _raw_path(meta):
            raise ValueError(f"Swiss metadata/path mismatch: {metadata_path}")
        group = groups[meta["stream_id"]]
        days = group.day.to_numpy(int)
        values = group.y.to_numpy(float)
        exact = group.label_exact.to_numpy(bool)
        with np.load(metadata_path.with_suffix(".npz"), allow_pickle=False) as archive:
            cache = {key: archive[key] for key in archive.files}
        origins = cache["origins"]
        if (origins.ndim != 1 or not np.issubdtype(origins.dtype, np.integer)
                or len(origins) == 0 or np.any(np.diff(origins) <= 0)):
            raise ValueError(f"Invalid Swiss origins: {metadata_path}")
        if (cache["forecasts"].shape != (len(origins), 6, 14)
                or cache["baselines"].shape != (len(origins), 4, 14)
                or not np.isfinite(cache["forecasts"]).all()
                or not np.isfinite(cache["baselines"]).all()):
            raise ValueError(f"Invalid Swiss prediction arrays: {metadata_path}")
        expected_mask = fc.observation_mask(days, meta["scenario"], meta["seed"], meta["stream_id"])
        if cache["mask"].dtype != np.dtype(bool) or not np.array_equal(cache["mask"], expected_mask):
            raise ValueError(f"Invalid Swiss intervention mask: {metadata_path}")
        # Match the original Swiss runner exactly (all Swiss labels are exact).
        train = expected_mask & (days + lag < validation)
        scale = max(float(np.median(np.abs(np.diff(values[train])))), 0.1) if train.sum() > 1 else 1.0
        yield dict(meta=meta, group=group, days=days, values=values, exact=exact,
                   mask=expected_mask, cache=cache, scale=scale, role=roles[meta["stream_id"]],
                   validation_start=validation, test_start=test)


def _source_runs(dataset, lag):
    if dataset == "swiss":
        yield from _swiss_runs(lag)
        return
    for run in ev.iter_runs(dataset, lag=lag):
        archive = run["cache"]
        try:
            run["cache"] = {key: archive[key] for key in archive.files}
        finally:
            archive.close()
        yield run


def _shared_signature(dataset, horizon):
    code_paths = [Path(__file__), Path(ideation.__file__), Path(core.__file__),
                  Path(ev.__file__), Path(fc.__file__)]
    return {
        "schema": SCHEMA, "horizon": horizon, "names": list(NAMES),
        "data_sha256": fc.digest(ROOT / "data" / "processed" / f"{dataset}_observations.csv"),
        "module_sha256": {path.name: fc.digest(path) for path in code_paths},
        "proposal_config_sha256": fc.digest(ROOT / "configs" / "proposal_run.json"),
        "context_days": 256, "feedback_origin_window_days": 84,
        "trend_q_over_r": 0.001, "trend_robust_clip": 2,
        "feedback_policy": "retained exact released reports; fully mature horizons; unique-date averaging",
    }


def _signature(run, shared):
    path = _raw_path(run["meta"])
    meta = {key: run["meta"][key] for key in ("dataset", "stream_id", "scenario", "seed", "lag")}
    return dict(shared, meta=meta, raw_cache_sha256=fc.digest(path),
                raw_metadata_sha256=fc.digest(path.with_suffix(".json")),
                validation_start=int(run["validation_start"]), test_start=int(run["test_start"]),
                scale=float(run["scale"]), role=run["role"])


def _build_arrays(run, horizon):
    """Compute all components on exactly the cached origins and fixed masks."""
    meta, raw = run["meta"], run["cache"]
    origins = np.asarray(raw["origins"], dtype=np.int64).copy()
    days, values, mask, exact = (run[key] for key in ("days", "values", "mask", "exact"))
    lag = meta["lag"]
    n, k = len(origins), len(NAMES)
    predictions = np.empty((n, k, horizon), dtype=np.float64)
    predictions[:, :5] = raw["forecasts"][:, :5, :horizon]
    baseline_indices = [1, 2, 3] if meta["dataset"] == "swiss" else [fc.BASE_NAMES.index(f"level_{q}") for q in ("0.01", "0.1", "1")]
    predictions[:, 5:8] = raw["baselines"][:, baseline_indices, :horizon]
    predictions[:, 8] = raw["baselines"][:, 0, :horizon]
    arrays = dict(origins=origins, predictions=predictions)
    arrays.update({key: np.empty((n, k), dtype=np.float64) for key in
                   ("feedback_loss_origin", "feedback_loss_date", "feedback_residual_date")})
    arrays.update({key: np.empty(n, dtype=np.int64) for key in ("n_backtests", "n_unique", "n_recent28")})
    arrays.update({key: np.empty(n, dtype=np.float64) for key in
                   ("feedback_age", "sample_age", "censored_fraction28")})
    for i, origin in enumerate(origins):
        available = mask & (days + lag <= origin)
        visible = available & (days >= origin - 255)
        vd, vy = days[visible], values[visible]
        if len(vd) < 3:
            raise ValueError(f"Cached origin lacks original three-sample support: {meta}, {origin}")
        for j, window in enumerate((7, 14, 28), start=9):
            predictions[i, j] = ideation.robust_level_forecast(
                int(origin), vd, vy, horizon, window_days=window)
        predictions[i, 12] = core.forecast_damped_local_trend(int(origin), vd, vy, horizon)
        for j, clip in ((13, float("inf")), (14, 2)):
            predictions[i, j] = ideation.robust_trend_forecast(
                int(origin), vd, vy, horizon, q_over_r=0.001, clip=clip)
        if meta["dataset"] in ("cdc", "swiss"):
            np.maximum(predictions[i], 0, out=predictions[i])
        recent = available & (days > origin - 28)
        arrays["sample_age"][i] = origin - days[available][-1]
        arrays["n_recent28"][i] = recent.sum()
        arrays["censored_fraction28"][i] = float(np.mean(~exact[recent])) if recent.any() else np.nan
    if not np.isfinite(predictions).all():
        raise ValueError(f"Nonfinite component forecasts: {meta}")
    # This second pass sees the completed prediction bank, but the feedback
    # helper itself enforces availability, permanent masking and maturity.
    for i, origin in enumerate(origins):
        feedback = ideation.feedback_by_date(int(origin), origins, predictions, days, values,
            exact, mask, lag, horizon, run["scale"], window_days=84)
        for destination, source in (("feedback_loss_origin", "loss_origin"),
                                    ("feedback_loss_date", "loss_date"),
                                    ("feedback_residual_date", "residual_date"),
                                    ("n_backtests", "n_backtests"),
                                    ("n_unique", "n_unique"), ("feedback_age", "age")):
            arrays[destination][i] = feedback[source]
    return arrays


def _validate_arrays(arrays, raw_origins, horizon):
    if set(arrays) != set(ARRAY_KEYS):
        raise ValueError("Unexpected derived bank array keys")
    n, k = len(raw_origins), len(NAMES)
    if not np.array_equal(arrays["origins"], raw_origins):
        raise ValueError("Derived bank origins differ from original origins")
    for key, value in arrays.items():
        shape = ((n, k, horizon) if key == "predictions" else (n, k)
                 if key.startswith("feedback_loss_") or key == "feedback_residual_date" else (n,))
        if value.shape != shape:
            raise ValueError(f"Invalid derived array shape: {key}")
        if key in ("feedback_age", "censored_fraction28"):
            continue
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite derived array: {key}")
    if np.any(np.isnan(arrays["feedback_age"])) or np.any(arrays["feedback_age"] < 0):
        raise ValueError("Invalid feedback ages")
    censored = arrays["censored_fraction28"]
    if np.any(np.isinf(censored)) or np.any((censored < 0) | (censored > 1)):
        raise ValueError("Invalid causal censoring fractions")


def _cache_arrays(run, horizon, signature, use_cache):
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    path = CACHE_DIR / f"{_raw_path(run['meta']).stem}_h{horizon}_{key[:16]}.npz"
    metadata_path = path.with_suffix(".json")
    if use_cache and path.exists() and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("signature") != signature or metadata.get("archive_sha256") != fc.digest(path):
            raise ValueError(f"Derived bank cache integrity check failed: {path}")
        with np.load(path, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        status = "loaded"
    else:
        arrays = _build_arrays(run, horizon)
        _validate_arrays(arrays, run["cache"]["origins"], horizon)
        status = "built"
        if use_cache:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=CACHE_DIR, suffix=".npz", delete=False) as handle:
                temporary = Path(handle.name)
            try:
                np.savez_compressed(temporary, **arrays)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            metadata = {"signature": signature, "archive_sha256": fc.digest(path),
                        "note": "Only forecasts, causal mature feedback and issuance-time features; no evaluator labels."}
            with tempfile.NamedTemporaryFile(mode="w", dir=CACHE_DIR, suffix=".json", delete=False) as handle:
                json.dump(metadata, handle, indent=2)
                handle.write("\n")
                temporary = Path(handle.name)
            try:
                temporary.replace(metadata_path)
            finally:
                temporary.unlink(missing_ok=True)
    _validate_arrays(arrays, run["cache"]["origins"], horizon)
    return arrays, status


def load_banks(datasets=("cdc", "stanford", "swiss"), lag=0, horizon=14, *, cache=True, progress=True):
    """Load component banks, constructing only missing isolated caches.

    ``cache=False`` computes in memory and never creates output files. Returned
    truth arrays are for a separate evaluator; online choices must use only the
    provided causal feedback/features. Arrays contain all cached warmup origins
    as well as validation and test origins. No origin is selected by its future
    outcomes. At most one original compressed archive is open at a time.
    """
    datasets, lag, horizon = _arguments(datasets, lag, horizon)
    result = []
    for dataset in datasets:
        shared = _shared_signature(dataset, horizon)
        count = 0
        for run in _source_runs(dataset, lag):
            signature = _signature(run, shared)
            arrays, status = _cache_arrays(run, horizon, signature, cache)
            raw = run.pop("cache")
            run["meta"] = signature["meta"].copy()
            run.update(arrays, names=list(NAMES), horizon=horizon, cache_signature=signature)
            result.append(run)
            del raw
            count += 1
            if progress:
                meta = run["meta"]
                print(f"{status}: {dataset} {meta['stream_id']} {meta['scenario']}/{meta['seed']} "
                      f"lag{lag} h{horizon}: {len(run['origins'])} origins, {len(NAMES)} components", flush=True)
        if count == 0:
            raise FileNotFoundError(f"No existing source caches for {dataset}, lag={lag}; neural generation is disabled")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["cdc", "stanford", "swiss"])
    parser.add_argument("--lag", type=int, choices=[0, 2, 7], default=0)
    parser.add_argument("--horizon", type=int, choices=[7, 14], default=14)
    parser.add_argument("--no-cache", action="store_true", help="Compute in memory without writing archives")
    args = parser.parse_args()
    banks = load_banks(args.datasets, args.lag, args.horizon, cache=not args.no_cache)
    print(f"Ready: {len(banks)} runs, {sum(len(run['origins']) for run in banks)} origins; no evaluator scores computed.")


if __name__ == "__main__":
    main()
