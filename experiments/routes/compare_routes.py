"""Paired archived route comparison, keeping protocols and units separate."""

import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "irregular" / "runs"
PROTOCOLS = ("tycho", "cdc", "cdc_matched")
KEY = ["stream", "origin", "condition"]
PAIRS = {
    "linear_minus_raw": ("simple_chronos", "raw_chronos"),
    "backfill_minus_raw": ("backfill_chronos", "raw_chronos"),
    "backfill_minus_linear": ("backfill_chronos", "simple_chronos"),
    "time_minus_no_time": ("time_gru", "no_time_gru"),
    "time_minus_grid": ("time_gru", "grid_gru"),
    "no_time_minus_grid": ("no_time_gru", "grid_gru"),
    "no_time_minus_linear": ("no_time_gru", "simple_chronos"),
    "no_time_minus_backfill": ("no_time_gru", "backfill_chronos"),
}


def compare(destination):
    destination.mkdir(parents=True, exist_ok=False)
    tables, pairs, diagnostics = [], [], []
    for protocol in PROTOCOLS:
        data = pd.read_csv(ARCHIVE / protocol / "origins.csv.gz", dtype={"mask": str})
        for split, rows in data.groupby("split"):
            assert rows.groupby(KEY)[["targets", "mask"]].nunique().eq(1).all().all()
            assert rows.groupby(["stream", "origin"]).targets.nunique().eq(1).all()
            losses = rows.pivot(index=KEY, columns="method", values="mae")
            assert rows.groupby(KEY).size().eq(len(losses.columns)).all()
            support = losses.notna().all(axis=1)
            series = losses[support].groupby(["condition", "stream"]).mean()
            table = series.groupby("condition").mean()
            for method in losses.columns:
                table[method + "_coverage"] = (
                    losses[method].notna().groupby("condition").mean()
                )
            table["n_paired"] = support.groupby("condition").sum()
            table["n_planned"] = support.groupby("condition").size()
            for label, (a, b) in PAIRS.items():
                d = (series[a] - series[b]).rename("delta").reset_index()
                table[label] = d.groupby("condition").delta.mean()
                pairs.append(d.assign(protocol=protocol, split=split, contrast=label))
            for method in losses.columns:
                table[method + "_delta_native"] = (
                    table[method] - table.at["native", method]
                )
            tables.append(table.reset_index().assign(protocol=protocol, split=split))
            if split == "validation":
                # Compare the actual model forecast to simply reusing the final report.
                geom = rows[rows.method == "persistence"].set_index(KEY)
                strat = pd.cut(
                    geom.age,
                    [-1, 0, 2, 7, float("inf")],
                    labels=["0", "1-2", "3-7", "8+"],
                )
                for band, subset in losses.groupby(strat, observed=True):
                    g = subset.groupby("stream").mean().mean()
                    diagnostics.append(
                        dict(
                            protocol=protocol,
                            age_band=band,
                            windows=len(subset),
                            sites=subset.index.get_level_values("stream").nunique(),
                            **g.to_dict(),
                        )
                    )
    pd.concat(tables).to_csv(destination / "main.csv", index=False)
    pd.concat(pairs).to_csv(destination / "paired_series.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(destination / "validation_age.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("destination", type=Path)
    compare(p.parse_args().destination)
