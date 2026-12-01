"""Verify paired panels and produce cross-condition comparisons on common support."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def compare(runs, dest, matched_cdc=False):
    dest.mkdir(parents=True, exist_ok=False)
    tables, audits, shapes, imputation, contrasts = [], [], [], [], []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    for ax, dataset in zip(axes, ["tycho", "cdc"]):
        folder = runs / ("cdc_matched" if matched_cdc and dataset == "cdc" else dataset)
        audit = pd.read_csv(folder / "audit.csv")
        for split, g in audit.groupby("split", sort=False):
            audits.append(
                dict(
                    dataset=dataset,
                    split=split,
                    selected=len(g),
                    active=(g.observed > 0).sum(),
                    evaluable_series=(g.origins > 0).sum(),
                    grid_start=g.start.min(),
                    grid_end=g.end.max(),
                    first_report=g.first_report.dropna().min(),
                    last_report=g.last_report.dropna().max(),
                    reports=g.observed.sum(),
                    grid=g.grid.sum(),
                    coverage=g.observed.sum() / g.grid.sum(),
                    zeros=g.zeros.sum(),
                    censored=g.censored.sum(),
                    origins=g.origins.sum(),
                    handling=(
                        "Reported zero retained; absent week missing"
                        if dataset == "tycho"
                        else "Nondetect or raw zero: LOD/2 inputs only; exclude censored targets and feedback"
                    ),
                )
            )
        df = pd.read_csv(folder / "origins.csv.gz").query("split=='test'").copy()
        keys = ["stream", "origin"]
        expected = json.loads((folder / "lock.json").read_text())["config"][dataset][
            "conditions"
        ]
        assert df.groupby(keys).targets.nunique().eq(1).all()
        assert df.groupby(keys + ["condition"]).method.nunique().eq(10).all()
        assert df.groupby(keys).condition.nunique().eq(len(expected)).all()
        assert (
            len(df) == audit.query("split=='test'").origins.sum() * len(expected) * 10
        )
        masks = df.drop_duplicates(keys + ["condition"])
        assert df.groupby(keys + ["condition"]).mask.nunique().eq(1).all()
        if "block" in expected:
            assert (
                masks.query("condition!='native'")
                .groupby(keys)
                .retained.nunique()
                .eq(1)
                .all()
            )
        shapes.append(
            masks.groupby("condition")[["original", "retained", "age", "longest_gap"]]
            .mean()
            .assign(dataset=dataset)
        )
        common = df.groupby(keys).ok.transform("all")
        all_n = df.groupby("condition").size() / 10
        sub = df[common]
        by = sub.groupby(["condition", "method", "stream"]).mae.mean()
        scores = by.groupby(level=[0, 1]).mean().rename("mae").reset_index()
        scores["delta_native"] = scores.mae - scores.method.map(
            scores.query("condition=='native'").set_index("method").mae
        )
        scores["n_origins"] = len(sub.drop_duplicates(keys))
        scores["n_planned"] = scores.condition.map(all_n).astype(int)
        scores["series"] = sub.stream.nunique()
        scores["dataset"] = dataset
        tables.append(scores)
        by = by.unstack("method")
        for a, b in [
            ("time_gru", "no_time_gru"),
            ("time_gru", "grid_gru"),
            ("backfill_chronos", "simple_chronos"),
            ("fgr", "equal_four"),
        ]:
            diff = (by[a] - by[b]).rename("delta_mae").reset_index()
            contrasts.append(diff.assign(dataset=dataset, method=a, reference=b))
        filled = df[df.method.isin(["simple_chronos", "backfill_chronos"])].copy()
        assert filled.groupby(keys + ["condition"]).n_imputed.nunique().eq(1).all()
        sites = filled.groupby(["condition", "method", "stream"])[
            ["n_imputed", "n_hidden", "sum_fill_error"]
        ].sum()
        rates = (
            (sites.sum_fill_error / sites.n_imputed.replace(0, np.nan))
            .groupby(level=[0, 1])
            .mean()
        )
        sums = filled.groupby(["condition", "method"])[
            ["n_imputed", "n_hidden", "fallback_steps", "filled_steps"]
        ].sum()
        sums["fill_mae"] = rates
        imputation.append(sums.assign(dataset=dataset))
        pivot = scores.pivot(index="condition", columns="method", values="mae").reindex(
            expected
        )
        # Horizontal dots give every method a readable label and avoid crossing curves.
        methods = pivot.mean().sort_values().index
        for j, cond in enumerate(expected):
            ax.scatter(
                pivot.loc[cond, methods],
                np.arange(len(methods)) + (j - 1.5) * 0.13,
                label=cond,
                s=25,
            )
        ax.set_yticks(np.arange(len(methods)), methods)
        ax.invert_yaxis()
        ax.set_xlabel(
            "MAE (weekly cases)" if dataset == "tycho" else "MAE (log10[1 + copies/L])"
        )
        ax.set_title("Tycho · measles" if dataset == "tycho" else "CDC · wastewater")
        ax.legend(fontsize=8)
        ax.grid(axis="x", alpha=0.2)
    for name, frames in [
        ("common_mae", tables),
        ("paired_common", contrasts),
        ("gap_geometry", shapes),
        ("imputation", imputation),
    ]:
        pd.concat(frames).to_csv(
            dest / f"{name}.csv", index=name in {"gap_geometry", "imputation"}
        )
    pd.DataFrame(audits).to_csv(dest / "data_audit.csv", index=False)
    fig.savefig(dest / "main.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--matched-cdc", action="store_true")
    args = parser.parse_args()
    compare(args.runs, args.dest, args.matched_cdc)
