"""Validation-only tuning and paired retrospective evaluation.

Prediction caches contain no future labels. This module is the only place
evaluator truth is joined to predictions. Feedback uses a separate permanent
visibility mask, exact labels, and fully mature historical horizons.
"""
from __future__ import annotations
from collections import defaultdict
from datetime import date
import csv
import gzip
import hashlib
import json
from pathlib import Path
from functools import lru_cache

import numpy as np

from .forecasting import ROOT, BASE_NAMES, KINDS, dataset_dates, load_dataset, site_roles, digest
from . import core, forecasting


def inverse(y, dataset):
    values = np.power(10.0, np.clip(y, -30, 30))
    return np.maximum(values - 1, 0) if dataset == "cdc" else values


def baseline_concentration(origin, days, values, exact, mask, lag, dataset):
    available = mask & exact & (days + lag <= origin) & (days >= origin - 13)
    if not available.any():
        return np.nan
    return float(np.median(inverse(values[available], dataset)))


def feedback_features(origin, origins, forecasts, days, values, exact, mask, lag, horizon, scale, dataset):
    """Loss vector is computed ONLY from retained, mature, exact observations."""
    mature = (origins + horizon + lag <= origin) & (origins >= origin - 84)
    errors, direction_errors, seen = [], [], set()
    for pos in np.flatnonzero(mature):
        past = origins[pos]
        valid = mask & exact & (days > past) & (days <= past + horizon) & (days + lag <= origin)
        if not valid.any():
            continue
        leads = days[valid] - past - 1
        errors.append(np.mean(np.abs(forecasts[pos][:, leads] - values[valid]), axis=1) / scale)
        seen.update(days[valid].tolist())
        baseline = baseline_concentration(past, days, values, exact, mask, lag, dataset)
        endpoint = valid & (days > past + horizon - 7)
        if np.isfinite(baseline) and baseline > 0 and endpoint.any():
            e_leads = days[endpoint] - past - 1
            truth = float(np.median(inverse(values[endpoint], dataset))) > 1.25 * baseline
            pred = np.median(inverse(forecasts[pos][:, e_leads], dataset), axis=1) > 1.25 * baseline
            direction_errors.append((pred != truth).astype(float))
    k = forecasts.shape[1]
    if not errors:
        return np.zeros(k), np.zeros(k), 0, 0, 0
    direction_mean = np.mean(direction_errors, axis=0) if direction_errors else np.zeros(k)
    return (np.mean(errors, axis=0), direction_mean, len(errors),
            len(seen), max(seen) + lag)


def softmax_weights(loss, eta, n_feedback):
    k = len(loss)
    if n_feedback < 3:
        return np.ones(k) / k
    z = -eta * (loss - np.min(loss))
    w = np.exp(np.clip(z, -700, 0))
    return w / w.sum()


def adaptive_prediction(current, stats, origin, family, eta, lam=0, tau=0):
    error, direction, n_feedback, unique, latest = stats
    if family in {"fgr5", "robust_fgr5"}:
        loss = error
        w = softmax_weights(loss, eta, n_feedback)
        if family == "robust_fgr5":
            alpha = unique / (unique + tau) * np.exp(-max(origin - latest, 0) / 28) if unique else 0
            w = alpha * w + (1 - alpha) / 5
        prediction = w @ current
    else:
        w = softmax_weights(error[:4] + lam * direction[:4], eta, n_feedback)
        prediction = w @ current[:4]
    entropy = -float(np.sum(w * np.log(np.maximum(w, 1e-30))))
    return prediction, entropy


def parameter_grid():
    result = []
    for eta in [0.5, 2.0, 8.0, 32.0]:
        result.append(("fgr", eta, 0.0, 0.0))
        result.append(("fgr5", eta, 0.0, 0.0))
        for lam in [0.0, 0.25]:
            result.append(("fgr_direction", eta, lam, 0.0))
        for tau in [4.0, 12.0]:
            result.append(("robust_fgr5", eta, 0.0, tau))
    return result


@lru_cache(maxsize=8)
def expected_cache_signature(dataset):
    return {"data_sha256": digest(ROOT / "data" / "processed" / f"{dataset}_observations.csv"),
            "core_sha256": digest(core.__file__), "generator_sha256": digest(forecasting.__file__),
            "context": 256, "horizon": 14, "model_revision": "772f3d25d38aec6d914c8949dab4462e2d46f5d8",
            "candidates": KINDS, "baseline_names": BASE_NAMES}


def validate_cache(meta, cache, group, dataset):
    for key, value in expected_cache_signature(dataset).items():
        if meta.get(key) != value:
            raise ValueError(f"Stale/incompatible forecast cache: {key} for {meta.get('stream_id')}")
    origins = cache["origins"]
    n = len(origins)
    if origins.ndim != 1 or not np.issubdtype(origins.dtype, np.integer) or np.any(np.diff(origins) <= 0):
        raise ValueError("Cached origins must be strictly increasing integer calendar days")
    expected_shapes = {"forecasts": (n, len(KINDS), 14), "baselines": (n, len(BASE_NAMES), 14),
                       "mask": (len(group),), "staleness": (n,)}
    for name, shape in expected_shapes.items():
        if cache[name].shape != shape:
            raise ValueError(f"Invalid cached shape for {name}")
    if not np.isfinite(cache["forecasts"]).all() or not np.isfinite(cache["baselines"]).all():
        raise ValueError("Nonfinite cached forecasts")
    expected_mask = forecasting.observation_mask(group.day.to_numpy(int), meta["scenario"], meta["seed"], meta["stream_id"])
    if cache["mask"].dtype != np.dtype(bool) or not np.array_equal(cache["mask"], expected_mask):
        raise ValueError("Cached intervention mask does not match the fixed observation policy")


def iter_runs(dataset, lag=None):
    frame = load_dataset(dataset)
    roles = site_roles(frame)
    validation_start, test_start, _ = dataset_dates(dataset)
    grouped = {s: g for s, g in frame.groupby("stream_id")}
    for meta_path in sorted((ROOT / "results" / "cache" / dataset).glob("*.json")):
        meta = json.loads(meta_path.read_text())
        if lag is not None and meta["lag"] != lag:
            continue
        group = grouped[meta["stream_id"]]
        d, y = group.day.to_numpy(int), group.y.to_numpy(float)
        exact = group.label_exact.to_numpy(bool)
        cache = np.load(meta_path.with_suffix(".npz"))
        validate_cache(meta, cache, group, dataset)
        mask = cache["mask"].astype(bool)
        # This scale sees only retained pre-validation values, never hidden rows.
        train = mask & exact & (d + meta["lag"] < validation_start)
        scale = max(float(np.median(np.abs(np.diff(y[train])))), 0.1) if train.sum() > 1 else 1.0
        yield dict(meta=meta, group=group, days=d, values=y, exact=exact, cache=cache,
                   mask=mask, scale=scale, role=roles[meta["stream_id"]],
                   validation_start=validation_start, test_start=test_start)


def origin_examples(run, only_validation=False):
    meta, cache = run["meta"], run["cache"]
    d, y, exact, mask = run["days"], run["values"], run["exact"], run["mask"]
    for i, origin in enumerate(cache["origins"]):
        if origin < run["validation_start"]:
            continue
        split = "validation" if origin < run["test_start"] else "test"
        if only_validation and split != "validation":
            continue
        for h in [7, 14]:
            # No validation target may cross the held-out test boundary.
            if split == "validation" and origin + h >= run["test_start"]:
                continue
            targets = (d > origin) & (d <= origin + h)
            exact_targets = targets & exact
            if not targets.any():
                continue
            stats = feedback_features(origin, cache["origins"], cache["forecasts"],
                d, y, exact, mask, meta["lag"], h, run["scale"], meta["dataset"])
            yield dict(index=i, origin=int(origin), horizon=h, split=split,
                       targets=targets, exact_targets=exact_targets, stats=stats)


def mae(pred, example, run, exact=True):
    valid = example["exact_targets"] if exact else example["targets"]
    if not valid.any():
        return np.nan
    leads = run["days"][valid] - example["origin"] - 1
    return float(np.mean(np.abs(pred[leads] - run["values"][valid])))


def interval_error(pred, example, run):
    """Distance to measured intervals; a secondary partially identified loss.

    A nondetect identifies [0,LOD], not the exact LOD/2 proxy. Predictions
    inside that interval have zero distance; this is not exact latent MAE.
    """
    valid = example["targets"]
    leads = run["days"][valid] - example["origin"] - 1
    if run["meta"]["dataset"] != "cdc":
        return mae(pred, example, run)
    group = run["group"]
    low = np.log10(1 + group.censor_lower.to_numpy(float)[valid])
    high = np.log10(1 + group.censor_upper.to_numpy(float)[valid])
    p = pred[leads]
    return float(np.mean(np.maximum(low - p, 0) + np.maximum(p - high, 0)))


def tuning_key(meta, h):
    # Delay sensitivities use lag0 settings, never re-tune on delayed test data.
    return f"{meta['dataset']}|{meta['scenario']}|{h}"


def tune(datasets):
    """Choose global settings on development sites' validation period only."""
    scores = defaultdict(lambda: defaultdict(list))
    for dataset in datasets:
        for run in iter_runs(dataset, lag=0):
            if run["role"] == "transfer":
                continue
            meta, cache = run["meta"], run["cache"]
            cluster = (meta["stream_id"], meta["seed"])
            for ex in origin_examples(run, only_validation=True):
                if not ex["exact_targets"].any():
                    continue
                i, h = ex["index"], ex["horizon"]
                key = tuning_key(meta, h)
                current = cache["forecasts"][i, :, :h]
                for method, eta, lam, tau in parameter_grid():
                    pred, _ = adaptive_prediction(current, ex["stats"], ex["origin"], method, eta, lam, tau)
                    name = json.dumps([method, eta, lam, tau])
                    scores[(key, method, name)][cluster].append(mae(pred, ex, run))
                for j, name in enumerate(KINDS):
                    scores[(key, "fixed", name)][cluster].append(mae(current[j], ex, run))
                for j, name in enumerate(BASE_NAMES):
                    if j < 2:
                        continue
                    family = "kalman_level" if name.startswith("level") else "kalman_trend"
                    scores[(key, family, name)][cluster].append(mae(cache["baselines"][i, j, :h], ex, run))
    ranked = defaultdict(list)
    for (key, family, name), clusters in scores.items():
        sites = defaultdict(list)
        for (site, seed), values in clusters.items():
            sites[site].append(float(np.mean(values)))
        value = float(np.mean([np.mean(v) for v in sites.values()]))
        ranked[(key, family)].append({"candidate": name, "validation_mae": value, "sites": len(sites)})
    selected, all_scores = {}, {}
    for (key, family), candidates in ranked.items():
        candidates.sort(key=lambda x: (x["validation_mae"], x["candidate"]))
        selected.setdefault(key, {})[family] = candidates[0]["candidate"]
        all_scores.setdefault(key, {})[family] = candidates
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    freeze = {"selected": selected, "validation_scores": all_scores,
              "rule": "site-macro validation MAE, development sites only; delays inherit lag0 settings",
              "config_sha256": digest(ROOT / "configs" / "study.json"),
              "evaluation_code_sha256": digest(__file__),
              "data_sha256": {d: digest(ROOT / "data" / "processed" / f"{d}_observations.csv") for d in datasets}}
    (out / "frozen_validation_selection.json").write_text(json.dumps(freeze, indent=2) + "\n")
    return selected


def method_predictions(run, ex, selected):
    cache, meta = run["cache"], run["meta"]
    i, h = ex["index"], ex["horizon"]
    current = cache["forecasts"][i, :, :h]
    options = selected.get(tuning_key(meta, h), {})
    outputs = {"persistence": (cache["baselines"][i, 0, :h], np.nan),
               "local_trend": (cache["baselines"][i, 1, :h], np.nan)}
    for family, default in [("kalman_level", "level_0.1"), ("kalman_trend", "trend_0.001")]:
        index = BASE_NAMES.index(options.get(family, default))
        outputs[family] = (cache["baselines"][i, index, :h], np.nan)
    for j, name in enumerate(KINDS):
        outputs["native_missing" if name == "missing" else "chronos_" + name] = (current[j], np.nan)
    outputs["equal4"] = (current[:4].mean(axis=0), float(np.log(4)))
    outputs["equal5"] = (current.mean(axis=0), float(np.log(5)))
    error, _, n_feedback, _, _ = ex["stats"]
    outputs["select_best4"] = ((current[np.argmin(error[:4])] if n_feedback >= 3 else current[:4].mean(axis=0)), 0.)
    fixed = KINDS.index(options.get("fixed", "linear"))
    outputs["validation_fixed5"] = (current[fixed], np.nan)
    for family in ["fgr", "fgr_direction", "fgr5", "robust_fgr5"]:
        default = [family, 2.0, 0.0, 4.0 if family == "robust_fgr5" else 0.0]
        params = json.loads(options[family]) if family in options else default
        outputs[family] = adaptive_prediction(current, ex["stats"], ex["origin"], *params)
    return outputs


def evaluate(datasets, selected):
    output = ROOT / "results" / "evaluation.csv.gz"
    threshold_output = ROOT / "results" / "threshold_sensitivity.csv.gz"
    threshold_columns = ["dataset", "stream_id", "role", "scenario", "seed", "lag", "origin",
                         "horizon", "split", "method", "threshold", "actual_rise", "predicted_rise", "trend_valid"]
    columns = ["dataset", "stream_id", "state", "role", "scenario", "seed", "lag", "origin",
               "horizon", "split", "method", "mae", "mae_proxy", "mae_interval", "n_targets", "n_exact",
               "actual_rise", "predicted_rise", "trend_valid", "staleness", "n_feedback", "weight_entropy",
               "n_unique_feedback", "baseline_concentration", "threshold", "outage_active", "retained_per_week"]
    rows = 0
    with gzip.open(output, "wt", newline="") as f, gzip.open(threshold_output, "wt", newline="") as threshold_file:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        threshold_writer = csv.DictWriter(threshold_file, fieldnames=threshold_columns)
        threshold_writer.writeheader()
        for dataset in datasets:
            for run in iter_runs(dataset):
                meta, cache = run["meta"], run["cache"]
                d, y, exact, mask = run["days"], run["values"], run["exact"], run["mask"]
                for ex in origin_examples(run):
                    origin, h = ex["origin"], ex["horizon"]
                    baseline = baseline_concentration(origin, d, y, exact, mask, meta["lag"], dataset)
                    endpoint = ex["exact_targets"] & (d > origin + h - 7)
                    valid_trend = bool(endpoint.any() and np.isfinite(baseline) and baseline > 0)
                    truth_c = np.median(inverse(y[endpoint], dataset)) if valid_trend else np.nan
                    lead = d[endpoint] - origin - 1
                    recent = (d > origin - 84) & (d <= origin)
                    frequency = float((mask & recent).sum() / 12)
                    # Distinguish active outage intervals from the overall condition.
                    outage_active = False
                    if meta["scenario"] == "outage":
                        from .forecasting import observation_mask
                        outage_active = not bool(observation_mask(np.array([origin]), "outage", meta["seed"], meta["stream_id"])[0])
                    for method, (pred, entropy) in method_predictions(run, ex, selected).items():
                        pred_c = np.median(inverse(pred[lead], dataset)) if valid_trend else np.nan
                        # Main rows are threshold25%; supplementary labels are separate.
                        row = dict(dataset=dataset, stream_id=meta["stream_id"], state=run["group"].state.iloc[0],
                            role=run["role"], scenario=meta["scenario"], seed=meta["seed"], lag=meta["lag"],
                            origin=date.fromordinal(origin).isoformat(), horizon=h, split=ex["split"], method=method,
                            mae=mae(pred, ex, run), mae_proxy=mae(pred, ex, run, exact=False),
                            mae_interval=interval_error(pred, ex, run),
                            n_targets=int(ex["targets"].sum()), n_exact=int(ex["exact_targets"].sum()),
                            actual_rise=int(truth_c > 1.25 * baseline) if valid_trend else "",
                            predicted_rise=int(pred_c > 1.25 * baseline) if valid_trend else "",
                            trend_valid=int(valid_trend), staleness=int(cache["staleness"][ex["index"]]),
                            n_feedback=int(ex["stats"][2]), n_unique_feedback=int(ex["stats"][3]),
                            weight_entropy=entropy, baseline_concentration=baseline, threshold=0.25,
                            outage_active=int(outage_active), retained_per_week=frequency)
                        writer.writerow(row)
                        for threshold in [0.25, 0.5, 1.0]:
                            threshold_row = {key: row[key] for key in threshold_columns}
                            threshold_row.update(threshold=threshold,
                                actual_rise=int(truth_c > (1 + threshold) * baseline) if valid_trend else "",
                                predicted_rise=int(pred_c > (1 + threshold) * baseline) if valid_trend else "")
                            threshold_writer.writerow(threshold_row)
                        rows += 1
    print(f"Wrote {rows} evaluation rows to {output}", flush=True)
    return output
