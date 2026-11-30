"""Run the proposal with existing code/caches and one Swiss flow extension.

Outputs are isolated from the frozen pilot. --smoke runs one site per dataset,
one mask phase per scenario and lag zero, using the real cached/local model.
"""
from pathlib import Path
import argparse
from collections import defaultdict
import gzip
import json
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wastewater_fgr import core, evaluation as ev, forecasting as fc
from wastewater_fgr import flow


def swiss_runs(config, output, smoke=False):
    frame = fc.load_dataset("swiss")
    roles = fc.site_roles(frame)
    validation = fc.day(config["swiss_validation_start"])
    test = fc.day(config["swiss_test_start"])
    groups = list(frame.groupby("stream_id", sort=True))
    # Smoke must contain a development site and both temporal partitions.
    if smoke:
        groups = [g for g in groups if roles[g[0]] == "development" and g[1].day.max() > test][:1]
    model = None
    cache_dir = output / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    signature = {"config": config, "data": fc.digest(ROOT / "data/processed/swiss_observations.csv"),
                 "code": {p: fc.digest(p) for p in [__file__, core.__file__, fc.__file__, flow.__file__]}}
    for stream, group in groups:
        d, y, q = (group[c].to_numpy() for c in ["day", "y", "flow"])
        for scenario in config["scenarios"]:
            for seed in ([0] if smoke or scenario == "native" else config["seeds"]):
                for lag in ([0] if smoke else config["lags"]):
                    meta = dict(dataset="swiss", stream_id=stream, scenario=scenario, seed=seed, lag=lag)
                    path = cache_dir / f"{stream}_{scenario}_{seed}_lag{lag}.npz"
                    metadata_path = path.with_suffix(".json")
                    mask = fc.observation_mask(d, scenario, seed, stream)
                    expected = dict(signature, **meta)
                    if path.exists() and metadata_path.exists():
                        saved = json.loads(metadata_path.read_text())
                        if any(saved.get(k) != v for k, v in expected.items()):
                            raise ValueError(f"Incompatible cache {path}; choose a fresh output directory")
                        with np.load(path) as archive:
                            cache = {k: archive[k] for k in archive.files}
                    else:
                        contexts, bases, origins = [], [], []
                        start = time.perf_counter()
                        end = min(fc.day(config["swiss_end"]), d[-1]) - 14
                        for origin in range(validation - 84, end + 1, 7):
                            visible = mask & (d + lag <= origin) & (d >= origin - 255)
                            if visible.sum() < 3 or origin - d[visible][-1] > 42:
                                continue
                            vd, vy, vq = d[visible], y[visible], q[visible]
                            contexts.extend(core.reconstruction(origin, vd, vy, k) for k in fc.KINDS)
                            contexts.append(flow.flow_reconstruction(origin, vd, vy, vq))
                            bases.append([core.forecast_persistence(origin, vd, vy, 14)] +
                                [core.forecast_local_level_kalman(origin, vd, vy, 14, q_over_r=r)
                                 for r in [0.01, 0.1, 1.0]])
                            origins.append(origin)
                        if not origins:
                            continue
                        preparation_seconds = time.perf_counter() - start
                        if model is None:
                            model = fc.ChronosForecaster()
                        start = time.perf_counter()
                        pred = np.maximum(model.predict(np.asarray(contexts)).reshape(-1, 6, 14), 0)
                        cache = dict(origins=np.asarray(origins), forecasts=pred.astype("float32"),
                                     baselines=np.maximum(bases, 0), mask=mask)
                        saved = dict(expected, inference_seconds=time.perf_counter() - start,
                                     preparation_seconds=preparation_seconds, contexts=len(contexts),
                                     candidates=fc.KINDS + ["flow_linear"])
                        np.savez_compressed(path, **cache)
                        metadata_path.write_text(json.dumps(saved, indent=2) + "\n")
                        print(f"Swiss {stream} {scenario}/{seed}/lag{lag}: {len(origins)} origins", flush=True)
                    if (cache["forecasts"].shape != (len(cache["origins"]), 6, 14)
                            or not np.isfinite(cache["forecasts"]).all()
                            or not np.array_equal(cache["mask"], mask)):
                        raise ValueError(f"Invalid cache {path}")
                    train = mask & (d + lag < validation)
                    scale = max(float(np.median(np.abs(np.diff(y[train])))), .1) if train.sum() > 1 else 1.
                    yield dict(meta=meta, group=group, days=d, values=y, exact=group.label_exact.to_numpy(bool),
                               mask=mask, cache=cache, scale=scale, role=roles[stream],
                               validation_start=validation, test_start=test, horizons=config["horizons"])


def examples(run):
    """Same mature feedback and observed-target scoring as the existing pilot."""
    meta, cache = run["meta"], run["cache"]
    dataset = "stanford" if meta["dataset"] == "stanford" else "cdc"  # inverse transform family
    d, y, exact, mask = (run[k] for k in ["days", "values", "exact", "mask"])
    for i, origin in enumerate(cache["origins"]):
        if origin < run["validation_start"]:
            continue
        split = "validation" if origin < run["test_start"] else "test"
        for h in run.get("horizons", [7, 14]):
            if split == "validation" and origin + h >= run["test_start"]:
                continue
            valid = exact & (d > origin) & (d <= origin + h)
            if not valid.any():
                continue
            stats = ev.feedback_features(origin, cache["origins"], cache["forecasts"], d, y,
                                         exact, mask, meta["lag"], h, run["scale"], dataset)
            base = ev.baseline_concentration(origin, d, y, exact, mask, meta["lag"], dataset)
            endpoint = valid & (d > origin + h - 7)
            yield dict(index=i, origin=int(origin), horizon=h, split=split, valid=valid,
                       stats=stats, base=base, endpoint=endpoint, transform=dataset)


def parameters(family, config):
    if family == "fixed4":
        return list(range(4))
    if family == "kalman_level":
        return [1, 2, 3]
    return [[eta, lam] for eta in config["eta_grid"]
            for lam in (config["direction_lambda_grid"] if family == "fgr_direction" else [0.])]


def adaptive(current, stats, indices, params):
    eta, lam = params
    loss = stats[0][indices] + lam * stats[1][indices]
    return ev.softmax_weights(loss, eta, stats[2]) @ current[indices]


def selected_prediction(run, ex, family, param):
    current = run["cache"]["forecasts"][ex["index"], :, :ex["horizon"]]
    if family == "fixed4":
        return current[param]
    if family == "kalman_level":
        return run["cache"]["baselines"][ex["index"], param, :ex["horizon"]]
    indices = [0, 1, 2, 3, 5] if family == "fgr_flow5" else [0, 1, 2, 3]
    return adaptive(current, ex["stats"], indices, param)


def tune_swiss(runs, config):
    scores = defaultdict(lambda: defaultdict(list))
    for run in runs:
        if run["role"] == "transfer" or run["meta"]["lag"] != 0:
            continue
        for ex in examples(run):
            if ex["split"] != "validation":
                continue
            lead = run["days"][ex["valid"]] - ex["origin"] - 1
            for family in ["fixed4", "kalman_level", "fgr", "fgr_direction", "fgr_flow5"]:
                for param in parameters(family, config):
                    pred = selected_prediction(run, ex, family, param)
                    error = float(np.mean(np.abs(pred[lead] - run["values"][ex["valid"]])))
                    key = (ev.tuning_key(run["meta"], ex["horizon"]), family, json.dumps(param))
                    scores[key][(run["meta"]["stream_id"], run["meta"]["seed"])].append(error)
    ranked = defaultdict(list)
    for (key, family, param), clusters in scores.items():
        sites = defaultdict(list)
        for (site, seed), errors in clusters.items():
            sites[site].append(np.mean(errors))
        ranked[(key, family)].append((float(np.mean([np.mean(v) for v in sites.values()])), param))
    selected = {}
    for (key, family), candidates in ranked.items():
        error, param = min(candidates)
        selected.setdefault(key, {})[family] = json.loads(param)
    return selected


def predictions(run, ex, selected):
    meta, cache = run["meta"], run["cache"]
    i, h = ex["index"], ex["horizon"]
    current = cache["forecasts"][i, :, :h]
    out = {kind: current[j] for j, kind in enumerate(fc.KINDS)}
    out.update(equal4=current[:4].mean(axis=0), persistence=cache["baselines"][i, 0, :h],
               select_best4=(current[np.argmin(ex["stats"][0][:4])] if ex["stats"][2] >= 3
                             else current[:4].mean(axis=0)))
    options = selected[ev.tuning_key(meta, h)]
    if meta["dataset"] == "swiss":
        out.update(flow_linear=current[5], equal_flow5=current[[0, 1, 2, 3, 5]].mean(axis=0))
        for family, param in options.items():
            out[family] = selected_prediction(run, ex, family, param)
    else:
        out["fixed4"] = current[options["fixed4"]]
        out["kalman_level"] = cache["baselines"][i, fc.BASE_NAMES.index(options["kalman_level"]), :h]
        for family in ["fgr", "fgr_direction"]:
            _, eta, lam, _ = json.loads(options[family])
            out[family] = adaptive(current, ex["stats"], [0, 1, 2, 3], [eta, lam])
    return out


def score(runs, selected, thresholds):
    rows = []
    for run in runs:
        metadata = {k: run["meta"][k] for k in ["dataset", "stream_id", "scenario", "seed", "lag"]}
        reconstruction_errors = {}
        for ex in examples(run):
            lead = run["days"][ex["valid"]] - ex["origin"] - 1
            trend = bool(ex["endpoint"].any() and np.isfinite(ex["base"]) and ex["base"] > 0)
            endpoint = run["days"][ex["endpoint"]] - ex["origin"] - 1
            truth = np.median(ev.inverse(run["values"][ex["endpoint"]], ex["transform"])) if trend else np.nan
            if ex["origin"] not in reconstruction_errors:
                reconstruction_errors[ex["origin"]] = reconstruction_accuracy(run, ex["origin"])
            for method, pred in predictions(run, ex, selected).items():
                estimate = np.median(ev.inverse(pred[endpoint], ex["transform"])) if trend else np.nan
                # Fix the prediction window at issuance, independently of the
                # future collection schedule used to construct reference labels.
                calendar_estimate = np.median(ev.inverse(pred[-7:], ex["transform"])) if trend else np.nan
                reconstruction_mae, n_reconstruction = reconstruction_errors[ex["origin"]].get(method, (np.nan, 0))
                for threshold in thresholds:
                    rows.append(dict(**metadata, role=run["role"], origin=ex["origin"],
                        horizon=ex["horizon"], split=ex["split"], method=method, threshold=threshold,
                        mae=float(np.mean(np.abs(pred[lead] - run["values"][ex["valid"]]))),
                        reconstruction_mae=reconstruction_mae, n_reconstruction_targets=n_reconstruction,
                        n_targets=int(ex["valid"].sum()), n_feedback=ex["stats"][2],
                        n_unique_feedback=ex["stats"][3], trend_valid=trend,
                        actual_rise=float(truth > (1 + threshold) * ex["base"]) if trend else np.nan,
                        predicted_rise=float(estimate > (1 + threshold) * ex["base"]) if trend else np.nan,
                        predicted_rise_calendar=float(calendar_estimate > (1 + threshold) * ex["base"]) if trend else np.nan))
    return pd.DataFrame(rows)


def reconstruction_accuracy(run, origin):
    """Evaluator-only hidden past measurements, paired with subsequent error.

    Use the last 28 calendar days. Never impute a truth label; no reconstruction
    is assigned to a forecast ensemble or to the native-missing candidate.
    """
    d, y, mask = run["days"], run["values"], run["mask"]
    lag = run["meta"]["lag"]
    visible = mask & (d + lag <= origin) & (d >= origin - 255)
    hidden = ~mask & run["exact"] & (d + lag <= origin) & (d > origin - 28)
    if not hidden.any():
        return {}
    vd, vy = d[visible], y[visible]
    histories = {k: core.reconstruction(origin, vd, vy, k) for k in fc.KINDS[:4]}
    if run["meta"]["dataset"] == "swiss":
        histories["flow_linear"] = flow.flow_reconstruction(origin, vd, vy, run["group"].flow.to_numpy()[visible])
    positions = d[hidden] - (origin - 255)
    result = {}
    for kind, history in histories.items():
        available = np.isfinite(history[positions])
        count = int(available.sum())
        error = float(np.mean(np.abs(history[positions][available] - y[hidden][available]))) if count else np.nan
        result[kind] = (error, count)
    return result


def summarize(frame):
    keys = ["dataset", "scenario", "lag", "horizon", "split", "method", "threshold"]
    rows = []
    for key, group in frame.groupby(keys, observed=True):
        site = group.groupby(["stream_id", "seed"], observed=True).mae.mean().groupby("stream_id", observed=True).mean()
        valid = group[group.trend_valid]
        tp = int(((valid.actual_rise == 1) & (valid.predicted_rise == 1)).sum())
        pp, ap = int(valid.predicted_rise.sum()), int(valid.actual_rise.sum())
        rows.append(dict(zip(keys, key), mae=site.mean(), n_sites=len(site), origin_seed_rows=len(group),
                         trend_rows=len(valid), true_positives=tp, predicted_positives=pp, actual_positives=ap,
                         precision=tp / pp if pp else np.nan, recall=tp / ap if ap else np.nan))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=["cdc", "stanford", "swiss"], default=["cdc", "stanford", "swiss"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/proposal_run.json").read_text())
    if not config["horizons"] or not set(config["horizons"]) <= {7, 14} or 0 not in config["lags"]:
        parser.error("Use horizons 7 and/or 14 and include lag zero for validation selection")
    output = args.output or ROOT / "results" / ("proposal_smoke" if args.smoke else "proposal_run")
    output = output.resolve()
    if output == (ROOT / "results").resolve():
        parser.error("Use a separate output directory to protect frozen results")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        old = json.loads((output / "manifest.json").read_text())
        if old["smoke"] != args.smoke or old["datasets"] != args.datasets:
            parser.error("Output directory belongs to a different run; choose a new one")
    runs, selected = [], {}
    frozen = json.loads((ROOT / "results/frozen_validation_selection.json").read_text())
    for dataset in args.datasets:
        if dataset == "swiss":
            subset = list(swiss_runs(config, output, args.smoke))
            selected.update(tune_swiss(subset, config))
        else:
            expected = {"config_sha256": fc.digest(ROOT / "configs/study.json"),
                        "evaluation_code_sha256": fc.digest(ev.__file__)}
            if (any(frozen[k] != v for k, v in expected.items()) or
                    frozen["data_sha256"][dataset] != fc.digest(ROOT / f"data/processed/{dataset}_observations.csv")):
                raise ValueError("Frozen selection provenance mismatch; do not silently reuse stale settings")
            subset = list(ev.iter_runs(dataset, lag=0 if args.smoke else None))
            subset = [r for r in subset if r["meta"]["scenario"] in config["scenarios"] and
                      r["meta"]["seed"] in config["seeds"] and r["meta"]["lag"] in config["lags"]]
            if args.smoke:
                eligible = [r for r in subset if r["meta"]["scenario"] == "native" and
                            r["cache"]["origins"].max() >= r["test_start"]]
                stream = eligible[0]["meta"]["stream_id"] if eligible else None
                subset = [r for r in subset if r["meta"]["stream_id"] == stream and r["meta"]["seed"] == 0]
            for run in subset:
                archive = run["cache"]
                run["cache"] = {k: archive[k] for k in archive.files}
                archive.close()
                run["horizons"] = config["horizons"]
                for h in config["horizons"]:
                    key = ev.tuning_key(run["meta"], h)
                    options = dict(frozen["selected"][key])
                    # Restrict the existing validation table to the proposal's four candidates.
                    ranked = frozen["validation_scores"][key]["fixed"]
                    best = min((r for r in ranked if r["candidate"] in fc.KINDS[:4]),
                               key=lambda r: (r["validation_mae"], r["candidate"]))
                    options["fixed4"] = fc.KINDS.index(best["candidate"])
                    selected[key] = options
        if not subset:
            raise ValueError(f"No usable runs for {dataset}")
        if not args.smoke:
            expected_cells = {(scenario, seed, lag) for scenario in config["scenarios"]
                for seed in ([0] if scenario == "native" else config["seeds"])
                for lag in config["lags"]}
            present_cells = {(r["meta"]["scenario"], r["meta"]["seed"], r["meta"]["lag"]) for r in subset}
            if expected_cells - present_cells:
                raise ValueError(f"Missing forecast conditions for {dataset}: {sorted(expected_cells - present_cells)}; generate these caches before the full run")
        runs.extend(subset)
    (output / "selection.json").write_text(json.dumps(selected, indent=2) + "\n")
    # Bound Python dictionary memory to one site/scenario/phase/delay run.
    # The compact reread uses categories for repeated textual identifiers.
    row_count = 0
    with gzip.open(output / "evaluation.csv.gz", "wt") as handle:
        for index, run in enumerate(runs):
            part = score([run], selected, config["rise_thresholds"])
            if part.empty:
                continue
            part.to_csv(handle, index=False, header=row_count == 0)
            row_count += len(part)
            if index % 20 == 0:
                print(f"Scored {index + 1}/{len(runs)} runs; {row_count} rows", flush=True)
    frame = pd.read_csv(output / "evaluation.csv.gz", dtype={k: "category" for k in
                        ["dataset", "stream_id", "scenario", "role", "split", "method"]})
    assert len(frame) == row_count
    summarize(frame).to_csv(output / "summary.csv", index=False)
    manifest = dict(smoke=args.smoke, datasets=args.datasets, config=config, rows=len(frame),
                    code_sha256=fc.digest(__file__), selection_sha256=fc.digest(output / "selection.json"),
                    coverage=[dict(dataset=d, scenario=s, seed=int(seed), lag=int(lag), runs=int(n))
                              for (d, s, seed, lag), n in pd.DataFrame([
                                  {k: r["meta"][k] for k in ["dataset", "scenario", "seed", "lag"]}
                                  for r in runs]).value_counts().sort_index().items()],
                    data_sha256={d: fc.digest(ROOT / f"data/processed/{d}_observations.csv") for d in args.datasets},
                    surveillance_rule="predicted_rise_calendar uses all seven final-week forecast days; predicted_rise retains legacy observed-date scoring. Original direction-feedback weights are unchanged.",
                    note="Smoke is integration verification, not evidence of effectiveness. MAE is site-macro; summary.csv precision/recall retain legacy observed-date pooled scoring. Use analysis outputs for calendar-rule surveillance. Overlapping rows are not independent. See cache metadata for inference timing and results/runtime.json for frozen inference-cost benchmark.")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Saved {len(frame)} scored rows to {output}")


if __name__ == "__main__":
    main()
