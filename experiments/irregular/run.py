"""Run one source in a new destination, with fixed origins and shared masks."""

import argparse
import importlib.metadata
import json
import platform
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from models import Bolt, backfill, ensemble, simple, train_predict
from protocol import CONFIG, ROOT, panel, source
from wastewater_fgr.core import forecast_local_level_kalman


def evaluate(dataset, rows, out):
    costs, predictions, fills, fallback = {}, {}, {}, {}
    test = [i for i, r in enumerate(rows) if r["split"] != "train"]
    good = [i for i in test if np.isfinite(rows[i]["x"]).any()]
    h = CONFIG[dataset]["horizon"]
    for kind in ("grid_gru", "time_gru", "no_time_gru"):
        predictions[kind], costs[kind] = train_predict(rows, kind)
    inputs = [rows[i]["x"] for i in good]
    for kind in ("persistence", "kalman"):
        stamp = perf_counter()
        predictions[kind] = {}
        for i, x in zip(good, inputs):
            p = np.flatnonzero(np.isfinite(x))
            predictions[kind][i] = (
                np.repeat(x[p[-1]], h)
                if kind == "persistence"
                else forecast_local_level_kalman(
                    len(x) - 1, p, x[p], h, q_over_r=CONFIG["kalman_q_over_r"]
                )
            )
        costs[kind] = dict(infer_seconds=perf_counter() - stamp)
    bolt = Bolt()
    simple_inputs = [simple(x) for x in inputs]
    filled, counts = backfill(inputs, bolt)
    fallback = dict(zip(good, counts))
    for kind, contexts in [
        ("raw_chronos", inputs),
        ("simple_chronos", simple_inputs),
        ("backfill_chronos", filled),
    ]:
        predictions[kind] = dict(zip(good, bolt.batch(contexts, h, kind)))
    fills = {
        "simple_chronos": dict(zip(good, simple_inputs)),
        "backfill_chronos": dict(zip(good, filled)),
    }
    # Fixed unit loss scale (one reported case or one CDC log unit).
    eq, fgr = ensemble(
        inputs, [rows[i]["exact"] for i in good], bolt, h, dataset, [1.0] * len(good)
    )
    predictions.update(equal_four=dict(zip(good, eq)), fgr=dict(zip(good, fgr)))
    costs.update(bolt.cost)
    pd.DataFrame.from_dict(costs, orient="index").rename_axis("method_or_stage").to_csv(
        out / "cost.csv"
    )
    records = []
    for i in test:
        r = rows[i]
        x, target = r["x"], r["truth"]
        p = np.flatnonzero(np.isfinite(x))
        gaps = np.diff(np.r_[-1, p, len(x)]) - 1
        hidden = np.isfinite(r["raw"]) & ~np.isfinite(x) & r["exact"]
        base = x[-14:][r["exact"][-14:] & np.isfinite(x[-14:])]
        base = (
            np.median(np.expm1(np.log(10) * base))
            if dataset == "cdc" and len(base)
            else np.nan
        )
        observed = target[-7:][np.isfinite(target[-7:])]
        has_label = dataset == "cdc" and base > 0 and len(observed) > 0
        for method, outputs in predictions.items():
            y = outputs.get(i)
            record = {k: r[k] for k in ("stream", "origin", "split", "condition")}
            record.update(
                method=method,
                retained=len(p),
                original=np.isfinite(r["raw"]).sum(),
                longest_gap=gaps.max(),
                age=len(x) - 1 - p[-1] if len(p) else np.nan,
                mask="".join("1" if v else "0" for v in np.isfinite(x)),
                n_targets=np.isfinite(target).sum(),
                targets=json.dumps(
                    [float(v) if np.isfinite(v) else None for v in target]
                ),
                prediction=json.dumps(y.tolist()) if y is not None else "",
                ok=y is not None,
                mae=np.nanmean(np.abs(y - target)) if y is not None else np.nan,
                n_hidden=hidden.sum(),
                n_imputed=0,
                sum_fill_error=np.nan,
                rise=(
                    (np.median(np.expm1(np.log(10) * observed)) > 1.25 * base)
                    if has_label
                    else np.nan
                ),
                alert_ratio=(
                    np.median(np.expm1(np.log(10) * y[-7:])) / base
                    if has_label and y is not None
                    else np.nan
                ),
            )
            if method in fills and i in fills[method]:
                z = fills[method][i]
                valid = hidden & np.isfinite(z)
                record.update(
                    n_imputed=valid.sum(),
                    sum_fill_error=np.abs(z[valid] - r["raw"][valid]).sum(),
                )
                if method == "backfill_chronos":
                    record["fallback_steps"] = fallback[i]
                    record["filled_steps"] = (np.isfinite(z) & ~np.isfinite(x)).sum()
            records.append(record)
    return pd.DataFrame(records)


def summarize(df, out, dataset):
    test = df[df.split == "test"]
    keys = ["condition", "method", "stream"]
    by = (
        test.groupby(keys)
        .agg(
            mae=("mae", "mean"),
            coverage=("ok", "mean"),
            origins=("ok", "size"),
            eligible_fill=("n_hidden", "sum"),
            scored_fill=("n_imputed", "sum"),
            fill_error=("sum_fill_error", "sum"),
        )
        .reset_index()
    )
    by["fill_mae"] = by.fill_error / by.scored_fill.replace(0, np.nan)
    by.to_csv(out / "series.csv", index=False)
    summary = (
        by.groupby(keys[:2])
        .agg(
            mae=("mae", "mean"),
            coverage=("coverage", "mean"),
            fill_mae=("fill_mae", "mean"),
            series=("mae", "count"),
            origins=("origins", "sum"),
        )
        .reset_index()
    )
    summary["delta_native"] = summary.mae - summary.method.map(
        summary[summary.condition == "native"].set_index("method").mae
    )
    summary.to_csv(out / "summary.csv", index=False)
    comparisons = [
        ("backfill_chronos", "simple_chronos"),
        ("time_gru", "no_time_gru"),
        ("time_gru", "grid_gru"),
        ("time_gru", "backfill_chronos"),
        ("fgr", "equal_four"),
    ]
    wide = test.pivot(
        index=["condition", "stream", "origin"], columns="method", values="mae"
    )
    differences = []
    for a, b in comparisons:
        paired = (
            (wide[a] - wide[b]).groupby(level=[0, 1]).agg(["mean", "count", "size"])
        )
        differences.append(paired.assign(method=a, reference=b))
    pd.concat(differences).to_csv(out / "paired.csv")
    if dataset == "cdc":
        alarms = []
        for (cond, method), g in df.groupby(["condition", "method"]):
            val = g[(g.split == "validation") & g.alert_ratio.notna()]
            negatives = val[val.rise == False]
            threshold = np.nan
            if len(negatives):
                # Lowest threshold within the validation macro-site FPR budget.
                vals = negatives.alert_ratio.to_numpy()
                weights = (
                    1
                    / negatives.groupby("stream").stream.transform("size").to_numpy()
                    / negatives.stream.nunique()
                )
                order = np.argsort(vals)
                threshold = vals[order][
                    np.searchsorted(
                        np.cumsum(weights[order]), 1 - CONFIG["alarm_fpr_budget"]
                    )
                ]
            for split in ["validation", "test"]:
                subset = g[(g.split == split) & g.alert_ratio.notna()]
                for rule, cut in [("common", 1.25), ("calibrated", threshold)]:
                    rates = (
                        subset.assign(alarm=subset.alert_ratio > cut)
                        .groupby(["rise", "stream"])
                        .alarm.mean()
                        .groupby(level=0)
                        .mean()
                    )
                    alarms.append(
                        dict(
                            condition=cond,
                            method=method,
                            split=split,
                            rule=rule,
                            threshold=cut,
                            sensitivity=(
                                rates.get(True, np.nan) if np.isfinite(cut) else np.nan
                            ),
                            fpr=(
                                rates.get(False, np.nan) if np.isfinite(cut) else np.nan
                            ),
                            positive=(subset.rise == True).sum(),
                            negative=(subset.rise == False).sum(),
                        )
                    )
        pd.DataFrame(alarms).to_csv(out / "alerts.csv", index=False)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))
    for method, g in summary.groupby("method"):
        v = g.set_index("condition").reindex(CONFIG[dataset]["conditions"])
        ax.plot(v.index, v.mae, marker="o", label=method)
    ax.set_ylabel(
        "Series-macro MAE (cases)"
        if dataset == "tycho"
        else "Site-macro MAE (log10 concentration +1 scale)"
    )
    ax.set_title(dataset.upper())
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "mae.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["tycho", "cdc"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--verify-lock",
        type=Path,
        help="Check the input snapshot, cohort and configuration before fitting",
    )
    parser.add_argument(
        "--matched-cdc",
        action="store_true",
        help="Exploratory equal-count CDC conditions, retraining the GRUs",
    )
    args = parser.parse_args()
    if args.matched_cdc:
        if args.dataset != "cdc":
            parser.error("--matched-cdc requires the CDC source")
        CONFIG["cdc"]["conditions"] = CONFIG["tycho"]["conditions"].copy()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    grid, streams, digest = source(args.dataset)
    if args.smoke:
        streams = dict(list(streams.items())[:2])
    manifest = dict(
        dataset=args.dataset,
        streams=list(streams),
        sha256=digest,
        smoke=args.smoke,
        config=CONFIG,
        python=platform.python_version(),
        packages={
            p: importlib.metadata.version(p)
            for p in (
                "torch",
                "numpy",
                "pandas",
                "transformers",
                "accelerate",
                "chronos-forecasting",
                "matplotlib",
            )
        },
    )
    if args.verify_lock:
        previous = json.loads(args.verify_lock.read_text())
        for key in ("dataset", "streams", "sha256", "smoke", "config"):
            if previous[key] != manifest[key]:
                raise ValueError(f"Replay mismatch in {key}")
    (out / "lock.json").write_text(json.dumps(manifest, indent=2))
    for name in ["model", "cdc_selection", "cdc_acquisition"]:
        path = ROOT / f"data/manifests/{name}.json"
        if path.exists() and (name == "model" or args.dataset == "cdc"):
            shutil.copy(path, out / path.name)
    rows, audit = panel(args.dataset, grid, streams)
    audit.to_csv(out / "audit.csv", index=False)
    print("Locked", list(streams), "windows", len(rows), flush=True)
    df = evaluate(args.dataset, rows, out)
    df.to_csv(out / "origins.csv.gz", index=False)
    summarize(df, out, args.dataset)


if __name__ == "__main__":
    main()
