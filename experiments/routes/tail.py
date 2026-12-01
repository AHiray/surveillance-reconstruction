"""Paired flat-tail and damped-tail Grid-GRU with locked future evaluations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from controls import ARCHIVE, CONFIG, KEY, PROTOCOLS, SEEDS, load, panel, predictions
from models import features, train_predict

HERE = Path(__file__).resolve().parent


def trend_features(x, kind):
    encoded, last, age, scale = features(x, kind)
    p = np.flatnonzero(np.isfinite(x))
    tail = len(x) - 1 - p[-1]
    if not tail or len(p) < 3:
        return encoded, last, age, scale
    a, b, c = p[-3:]
    slopes = [(x[j] - x[i]) / (j - i) for i, j in [(a, b), (b, c), (a, c)]]
    spacing = np.median([b - a, c - b])
    elapsed = np.arange(1, tail + 1)
    correction = np.median(slopes) * spacing * (-np.expm1(-elapsed / spacing))
    limit = np.ptp(x[[a, b, c]])
    encoded[c + 1 :, 0] = (
        np.maximum(0, x[c] + np.clip(correction, -limit, limit)) / scale
    )
    return encoded, last, age, scale


def heldout_sites(directory):
    path = directory / "observations.csv.gz"
    manifest = json.loads((directory / "manifest.json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["sha256"]
    cfg = CONFIG["cdc"]
    grid = pd.date_range(cfg["start"], cfg["end"])
    frame = pd.read_csv(path, parse_dates=["date"])
    streams = {
        r["stream_id"]: frame[frame.stream_id == r["stream_id"]]
        .set_index("date")
        .reindex(grid)
        for r in json.loads((directory / "selection.json").read_text())
    }
    rows, audit = panel("cdc", grid, streams)
    return [dict(r, split="new_sites") for r in rows if r["split"] == "test"], audit


def run(dest, protocols, site_dir):
    dest.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    all_predictions = []
    costs = []
    for protocol in protocols:
        extension = protocol == "tycho"
        rows = load(protocol, end="1955-12-31" if extension else None)
        if extension:
            cutoff = pd.Timestamp("1954-01-01")
            horizon = pd.Timedelta(weeks=CONFIG["tycho"]["horizon"])
            rows = [
                (
                    dict(r, split="new_period")
                    if pd.Timestamp(r["origin"]) >= cutoff
                    else r
                )
                for r in rows
                if not (
                    pd.Timestamp(r["origin"])
                    < cutoff
                    <= pd.Timestamp(r["origin"]) + horizon
                )
            ]
        if protocol == "cdc" and site_dir:
            extra, audit = heldout_sites(site_dir)
            rows.extend(extra)
            audit.to_csv(dest / "new_site_support.csv", index=False)
        archived = pd.read_csv(
            ARCHIVE / protocol / "origins.csv.gz", dtype={"mask": str}
        ).query("method=='grid_gru'")
        actual = []
        for r in rows:
            if r["split"] in ("validation", "test"):
                actual.append(
                    {
                        **{k: r[k] for k in KEY},
                        "mask": "".join(np.where(np.isfinite(r["x"]), "1", "0")),
                    }
                )
        pd.testing.assert_frame_equal(
            pd.DataFrame(actual).set_index(KEY).sort_index(),
            archived[KEY + ["mask"]].set_index(KEY).sort_index(),
        )
        for seed in SEEDS:
            CONFIG["seed"] = seed
            for method, fn in [("grid_gru", features), ("tail_trend", trend_features)]:
                outputs, cost = train_predict(rows, "grid_gru", feature_fn=fn)
                planned = {i for i, r in enumerate(rows) if r["split"] != "train"}
                if set(outputs) != planned:
                    raise ValueError(
                        f"Missing forecasts on {len(planned-set(outputs))} planned origins"
                    )
                df = predictions(rows, outputs, method, seed)
                if method == "grid_gru" and seed == 8803:
                    base = (
                        df[df.split.isin(["validation", "test"])]
                        .set_index(KEY)
                        .sort_index()
                    )
                    old = archived.set_index(KEY).sort_index()
                    pd.testing.assert_series_equal(base.targets, old.targets)
                    np.testing.assert_allclose(base.mae, old.mae, atol=1e-4, rtol=1e-5)
                all_predictions.append(df.assign(protocol=protocol))
                costs.append(dict(protocol=protocol, method=method, seed=seed, **cost))
    df = pd.concat(all_predictions)
    df.to_csv(dest / "origins.csv.gz", index=False)
    pd.DataFrame(costs).to_csv(dest / "cost.csv", index=False)
    ids = ["protocol", "split", "seed"] + KEY
    assert df.groupby(ids).targets.nunique().eq(1).all()
    pairs = df.pivot(index=ids, columns="method", values="mae")
    assert pairs.notna().all().all()
    pairs["delta"] = pairs.tail_trend - pairs.grid_gru
    site = pairs.groupby(["protocol", "split", "seed", "condition", "stream"]).mean()
    site.to_csv(dest / "paired_series.csv")
    score = site.groupby(["protocol", "split", "seed", "condition"]).mean()
    score["origins"] = pairs.groupby(["protocol", "split", "seed", "condition"]).size()
    score["streams"] = site.groupby(["protocol", "split", "seed", "condition"]).size()
    score.to_csv(dest / "scores.csv")
    score[["grid_gru", "tail_trend", "delta"]].groupby(
        ["protocol", "split", "seed"]
    ).mean().to_csv(dest / "seed_summary.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=PROTOCOLS)
    p.add_argument("--new-sites", type=Path)
    args = p.parse_args()
    run(args.dest, args.protocols, args.new_sites)
