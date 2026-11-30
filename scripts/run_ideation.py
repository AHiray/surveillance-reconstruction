"""Tracked, nested development of small wastewater forecast alternatives.

Screen/revise never score original test periods. After a separate written lock,
refit uses all original development-validation data and scores original tests.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wastewater_fgr import evaluation as ev, forecasting as fc, ideation
from ideation_bank import load_banks

OUT = ROOT / "results" / "ideation"
CONFIG_PATH = ROOT / "configs" / "ideation_round1.json"
CFG = json.loads(CONFIG_PATH.read_text())


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def event(name, **details):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "events.jsonl").open("a") as handle:
        handle.write(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(),
            event=name, driver_sha256=fc.digest(Path(__file__)),
            config_sha256=fc.digest(CONFIG_PATH), **details), allow_nan=False) + "\n")


def eligible(run, stage):
    origins = run["origins"]
    end = origins + CFG["horizon"] + run["meta"]["lag"]
    cutoff = fc.day(CFG["fit_cutoff"][run["meta"]["dataset"]])
    if stage in {"screen", "revise"}:
        return np.flatnonzero((origins >= run["validation_start"]) & (end < run["test_start"]) &
                              ((end < cutoff) | (origins >= cutoff)))
    return np.flatnonzero(((origins >= run["validation_start"]) & (end < run["test_start"])) |
                         (origins >= run["test_start"]))


def score_run(run, predictions, stage):
    """Join evaluator-only targets; this function is never used for online weights."""
    d, y, exact = (run[k] for k in ("days", "values", "exact"))
    dataset = run["meta"]["dataset"]
    transform = "stanford" if dataset == "stanford" else "cdc"
    cutoff = fc.day(CFG["fit_cutoff"][dataset])
    rows = []
    for i in eligible(run, stage):
        origin = int(run["origins"][i])
        valid = exact & (d > origin) & (d <= origin + CFG["horizon"])
        if not valid.any():
            continue
        pred = predictions[i]
        leads = d[valid] - origin - 1
        endpoint = valid & (d > origin + CFG["horizon"] - 7)
        base = ev.baseline_concentration(origin, d, y, exact, run["mask"],
                                         run["meta"]["lag"], transform)
        trend_valid = bool(endpoint.any() and np.isfinite(base) and base > 0)
        ratio = float(np.median(ev.inverse(pred[-7:], transform)) / base) if trend_valid else np.nan
        actual = float(np.median(ev.inverse(y[endpoint], transform)) > 1.25 * base) if trend_valid else np.nan
        if stage in {"screen", "revise"}:
            split = "fit" if origin + CFG["horizon"] + run["meta"]["lag"] < cutoff else "audit"
        else:
            split = "fit" if origin < run["test_start"] else "test"
        rows.append(dict(**run["meta"], role=run["role"], origin=origin, split=split,
            mae=float(np.mean(np.abs(pred[leads] - y[valid]))),
            signed_error=float(np.mean(pred[leads] - y[valid])), n_targets=int(valid.sum()),
            trend_valid=trend_valid, actual_rise=actual, risk_ratio=ratio,
            n_backtests=int(run["n_backtests"][i]), n_unique=int(run["n_unique"][i]),
            feedback_age=float(run["feedback_age"][i]), sample_age=float(run["sample_age"][i])))
    return pd.DataFrame(rows)


def macro(frame, value):
    if frame.empty:
        return float("nan")
    return float(frame.groupby(["stream_id", "seed"], observed=True)[value].mean()
                 .groupby("stream_id", observed=True).mean().mean())


def alarms(frame, threshold):
    valid = frame[frame.trend_valid].copy()
    valid["alarm"] = (valid.risk_ratio > threshold).astype(float)
    pos = valid[valid.actual_rise == 1]
    neg = valid[valid.actual_rise == 0]
    return dict(sensitivity=macro(pos, "alarm"), fpr=macro(neg, "alarm"),
                positive_sites=int(pos.stream_id.nunique()), negative_sites=int(neg.stream_id.nunique()),
                positives=int(pos[["stream_id", "origin"]].drop_duplicates().shape[0]),
                negatives=int(neg[["stream_id", "origin"]].drop_duplicates().shape[0]))


def calibrate(frame):
    support = alarms(frame, 1.25)
    if (support["positives"] < CFG["alarm_min_distinct_positive_origins"] or
            support["negatives"] < CFG["alarm_min_distinct_negative_origins"]):
        return dict(threshold="infinity", available=False, reason="insufficient distinct labeled origins")
    candidates = []
    for value in CFG["alarm_ratio_thresholds"]:
        t = float("inf") if value == "infinity" else value
        s = alarms(frame, t)
        if s["fpr"] <= CFG["alarm_fpr_budget"] + 1e-12:
            candidates.append((s["sensitivity"], -s["fpr"], t, value))
    chosen = max(candidates)
    return dict(threshold=chosen[-1], available=True,
                fit_sensitivity=chosen[0], fit_fpr=-chosen[1],
                positive_origins=support["positives"], negative_origins=support["negatives"])


def predict(run, method, params):
    p = run["predictions"]
    names = run["names"]
    q = params.get("q", 0.01)
    ki = names.index(f"kalman_{q:g}")
    if method == "kalman":
        return p[:, ki]
    if method in {"chronos_missing", "persistence", "damped_trend", "trend_plain", "trend_robust"}:
        return p[:, names.index(method)]
    if method == "median":
        return p[:, names.index(f"median_{params['window']}")]
    if method == "equal4":
        return p[:, :4].mean(axis=1)
    if method == "fgr4":
        weights = np.array([ideation.blend_weights(loss[:4], params["eta"], int(n))
                            for loss, n in zip(run["feedback_loss_origin"], run["n_backtests"])])
        return np.einsum("ok,okh->oh", weights, p[:, :4])
    alpha = params.get("alpha", 0.5)
    if method in {"equal_diverse", "static_diverse", "utility_diverse", "bias_diverse"}:
        pred = (1 - alpha) * p[:, ki] + alpha * p[:, 4]
        if method == "bias_diverse":
            residual = ((1-alpha)*run["feedback_residual_date"][:, ki] +
                        alpha*run["feedback_residual_date"][:, 4])
            share = run["n_unique"] / (run["n_unique"] + 12)
            correction = share * np.clip(residual, -0.5*run["scale"], 0.5*run["scale"])
            correction = np.where(run["n_backtests"] >= 3, correction, 0)
            pred = pred + correction[:, None]
        return np.maximum(pred, 0) if run["meta"]["dataset"] != "stanford" else pred
    if method in {"adaptive_origin", "adaptive_unique", "shrunk_unique"}:
        losses = run["feedback_loss_origin" if method == "adaptive_origin" else "feedback_loss_date"][:, [ki, 4]]
        weights = np.array([ideation.blend_weights(loss, params["eta"], int(n),
            prior=[1-alpha, alpha], n_unique=int(nu), age=float(age), tau=params.get("tau", 0))
            for loss, n, nu, age in zip(losses, run["n_backtests"], run["n_unique"], run["feedback_age"])])
        return np.einsum("ok,okh->oh", weights, p[:, [ki, 4]])
    raise ValueError(method)


def evaluate(runs, method, params, stage):
    frames = []
    for run in runs:
        indices = eligible(run, stage)
        # Scope all issuance-indexed arrays before prediction. Even unused
        # original-test feedback must not be consumed during screening.
        scoped = dict(run)
        for key in ("origins", "predictions", "feedback_loss_origin", "feedback_loss_date",
                    "feedback_residual_date", "n_backtests", "n_unique", "feedback_age",
                    "sample_age", "n_recent28", "censored_fraction28"):
            if key in scoped:
                scoped[key] = run[key][indices]
        if len(indices):
            frames.append(score_run(scoped, predict(scoped, method, params), stage))
    return pd.concat(frames, ignore_index=True)


def fit_rows(frame):
    # The single San Jose plant has no site transfer split; its role is external.
    return frame[(frame.split == "fit") & (frame.role != "transfer")]


def summarize(frame, threshold):
    rows = []
    t = float("inf") if threshold["threshold"] == "infinity" else threshold["threshold"]
    for (split, cohort), f in frame.groupby(["split", "cohort"], observed=True):
        raw, calibrated = alarms(f, 1.25), alarms(f, t)
        rows.append(dict(split=split, cohort=cohort, mae=macro(f, "mae"),
            signed_error=macro(f, "signed_error"), sites=int(f.stream_id.nunique()), origins=len(f),
            coverage=float(f.trend_valid.mean()), threshold=threshold["threshold"],
            calibration_available=threshold["available"],
            **{f"raw_{key}": value for key, value in raw.items()},
            **{f"cal_{key}": value for key, value in calibrated.items()}))
    return rows


def candidate_specs(q, alpha, stage):
    simple = ["chronos_missing", "persistence", "damped_trend", "trend_plain", "trend_robust", "equal4"]
    specs = [(m, [{}]) for m in simple]
    specs += [("median", [dict(window=w) for w in CFG["median_windows"]]),
              ("fgr4", [dict(eta=e) for e in CFG["eta_grid"]]),
              ("equal_diverse", [dict(q=q, alpha=0.5)]),
              ("static_diverse", [dict(q=q, alpha=a) for a in CFG["alpha_grid"]])]
    for method in ("adaptive_origin", "adaptive_unique"):
        specs.append((method, [dict(q=q, alpha=0.5, eta=e) for e in CFG["eta_grid"]]))
    specs.append(("shrunk_unique", [dict(q=q, alpha=alpha, eta=e, tau=t)
                  for e, t in itertools.product(CFG["eta_grid"], CFG["tau_grid"])]))
    if stage in {"revise", "refit"}:
        revision = json.loads((OUT / "round2_plan.json").read_text())
        if "bias_diverse" in revision["methods"]:
            specs.append(("bias_diverse", [dict(q=q, alpha=alpha)]))
        if "utility_diverse" in revision["methods"]:
            specs.append(("utility_diverse", [dict(q=q, alpha=a) for a in CFG["alpha_grid"]]))
    return specs


def run_stage(stage):
    if stage == "refit" and not (OUT / "method_lock.json").exists():
        raise RuntimeError("Write a method/evaluation lock before refit or scoring test periods")
    if stage == "revise" and not (OUT / "round2_plan.json").exists():
        raise RuntimeError("Record development evidence and a bounded revision plan first")
    target = OUT / stage
    if target.exists():
        raise FileExistsError(f"Preserving completed stage: {target}")
    target.mkdir(parents=True)
    event("stage_started", stage=stage)
    runs = load_banks(lag=CFG["lag"], horizon=CFG["horizon"], progress=False)
    records, grid, selected_rows, selections = [], [], [], {}
    for dataset, scenario in itertools.product(CFG["datasets"], CFG["scenarios"]):
        cell = [r for r in runs if r["meta"]["dataset"] == dataset and r["meta"]["scenario"] == scenario]
        key = f"{dataset}|{scenario}"
        selections[key] = {}
        print(f"{stage}: {key}, {len(cell)} runs", flush=True)
        def choose(method, candidates):
            options = []
            for params in candidates:
                frame = evaluate(cell, method, params, stage)
                fitting = fit_rows(frame)
                loss = macro(fitting, "mae")
                if not np.isfinite(loss):
                    raise ValueError(f"No fitting labels for {key}/{method}")
                alarm = calibrate(fitting)
                grid.append(dict(dataset=dataset, scenario=scenario, method=method,
                                 parameters=json.dumps(params, sort_keys=True), fit_mae=loss, **alarm))
                if method == "utility_diverse" and alarm["available"]:
                    rank = (-alarm["fit_sensitivity"], alarm["fit_fpr"], loss, params.get("alpha", 0))
                else:
                    rank = (loss,)
                options.append((rank, params, frame, alarm))
            _, params, frame, alarm = min(options, key=lambda o: o[0])
            selections[key][method] = dict(parameters=params, calibration=alarm)
            frame["cohort"] = np.where(frame.role == "transfer", "transfer", "development")
            frame["method"] = method
            selected_rows.append(frame)
            records.extend(dict(dataset=dataset, scenario=scenario, method=method, **row)
                           for row in summarize(frame, alarm))
            return params
        q = choose("kalman", [dict(q=q) for q in CFG["kalman_grid"]])["q"]
        # Static prior is fitted strictly within the same permitted fitting window.
        static_options = []
        for a in CFG["alpha_grid"]:
            f = evaluate(cell, "static_diverse", dict(q=q, alpha=a), stage)
            static_options.append((macro(fit_rows(f), "mae"), a))
        alpha = min(static_options)[1]
        for method, candidates in candidate_specs(q, alpha, stage):
            choose(method, candidates)
    pd.DataFrame(records).to_csv(target / "summary.csv", index=False)
    pd.DataFrame(grid).to_csv(target / "parameter_grid.csv", index=False)
    pd.concat(selected_rows, ignore_index=True).to_csv(target / "selected_origins.csv.gz", index=False)
    write_json(target / "selection.json", selections)
    manifest = dict(stage=stage, completed=datetime.now(timezone.utc).isoformat(),
                    config_sha256=fc.digest(CONFIG_PATH), driver_sha256=fc.digest(Path(__file__)),
                    ideation_sha256=fc.digest(Path(ideation.__file__)),
                    bank_script_sha256=fc.digest(ROOT / "scripts" / "ideation_bank.py"),
                    dataset_sha256={d: fc.digest(ROOT / "data" / "processed" / f"{d}_observations.csv")
                                    for d in CFG["datasets"]},
                    run_count=len(runs), selected_rows=sum(len(f) for f in selected_rows),
                    files={p.name: fc.digest(p) for p in target.iterdir() if p.is_file()})
    if stage == "refit":
        manifest["method_lock_sha256"] = fc.digest(OUT / "method_lock.json")
    write_json(target / "manifest.json", manifest)
    event("stage_completed", stage=stage, manifest_sha256=fc.digest(target / "manifest.json"))
    print(f"Completed {stage}: {manifest['selected_rows']} scored method/origin rows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["screen", "revise", "refit"])
    args = parser.parse_args()
    try:
        run_stage(args.stage)
    except Exception as error:
        event("stage_failed", stage=args.stage, error=repr(error))
        raise
