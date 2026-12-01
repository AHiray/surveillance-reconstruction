"""Matched-information comparison of interior fills; each downstream GRU is refit."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from controls import ARCHIVE, CONFIG, KEY, load, predictions
from models import Bolt, features, simple, train_predict

DESIGN = json.loads((HERE / "design.json").read_text())


def fill_windows(histories, bolt):
    fills = {method: [simple(x) for x in histories] for method in DESIGN["methods"]}
    ledger = []
    left_contexts = []
    right_contexts = []
    supported = []
    for i, x in enumerate(histories):
        observed = np.flatnonzero(np.isfinite(x))
        for j, (a, b) in enumerate(zip(observed, observed[1:])):
            m = b - a - 1
            if m == 0:
                continue
            left_short = j + 1 < DESIGN["minimum_observations_per_side"]
            right_short = (
                len(observed) - j - 1 < DESIGN["minimum_observations_per_side"]
            )
            ledger.append(
                dict(
                    window=i,
                    left=a,
                    right=b,
                    length=m,
                    left_short=left_short,
                    right_short=right_short,
                    fallback=left_short or right_short,
                )
            )
            if left_short or right_short:
                continue
            supported.append((i, a, b))
            left_contexts.append(x[: a + 1])
            right_contexts.append(x[b:][::-1])
    if supported:
        # The upper bound depends only on configured history length. Chronos-Bolt
        # produces all these leads in one head pass for the 26-week Tycho input.
        horizon = len(histories[0]) - 2
        forward = bolt.batch(left_contexts, horizon, "left")
        backward = bolt.batch(right_contexts, horizon, "right")
        for (i, a, b), f, r in zip(supported, forward, backward):
            m = b - a - 1
            right_weight = np.arange(1, m + 1) / (m + 1)
            fills["left"][i][a + 1 : b] = f[:m]
            fills["bidirectional"][i][a + 1 : b] = (1 - right_weight) * f[
                :m
            ] + right_weight * r[:m][::-1]
    return fills, pd.DataFrame(ledger)


def fill_scores(rows, fills, gaps):
    scored = []
    for g in gaps.itertuples():
        r = rows[g.window]
        sl = slice(g.left + 1, g.right)
        truth = r["raw"][sl]
        valid = np.isfinite(truth) & r["exact"][sl]
        for method, values in fills.items():
            scored.append(
                dict(
                    stream=r["stream"],
                    origin=r["origin"],
                    condition=r["condition"],
                    split=r["split"],
                    left=g.left,
                    right=g.right,
                    method=method,
                    length=g.length,
                    left_short=g.left_short,
                    right_short=g.right_short,
                    fallback=g.fallback,
                    n=int(valid.sum()),
                    error=float(abs(values[g.window][sl][valid] - truth[valid]).sum()),
                )
            )
    return pd.DataFrame(scored)


def encoder(cache):
    def encode(x, kind):
        z, last, age, scale = features(x, kind)
        z[:, 0] = np.nan_to_num(cache[x.tobytes()]) / scale
        return z, last, age, scale

    return encode


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    # Truncate the source grid before constructing examples.
    rows = load("tycho", end="1951-12-31")
    assert {r["split"] for r in rows} == {"train", "validation"}
    bolt = Bolt()
    histories = [r["x"] for r in rows]
    fills, ledger = fill_windows(histories, bolt)
    gaps = fill_scores(rows, fills, ledger)
    gaps.to_csv(out / "gaps.csv.gz", index=False)
    keys = ["split", "condition", "method"]
    gap_summary = gaps.groupby(keys).agg(
        gaps=("n", "size"),
        fallback_gaps=("fallback", "sum"),
        left_short=("left_short", "sum"),
        right_short=("right_short", "sum"),
        positions=("length", "sum"),
        hidden_scored=("n", "sum"),
    )
    gap_summary["fallback_positions"] = (
        gaps[gaps.fallback]
        .groupby(keys)
        .length.sum()
        .reindex(gap_summary.index, fill_value=0)
    )
    gap_summary["fallback_gap_fraction"] = gap_summary.fallback_gaps / gap_summary.gaps
    gap_summary["fallback_position_fraction"] = (
        gap_summary.fallback_positions / gap_summary.positions
    )
    for label, subset in [
        ("fill_mae", gaps),
        ("supported_fill_mae", gaps[~gaps.fallback]),
    ]:
        s = subset.groupby(keys + ["stream"])[["error", "n"]].sum()
        gap_summary[label] = (
            (s.error / s.n.replace(0, np.nan)).groupby(level=[0, 1, 2]).mean()
        )
    gap_summary.to_csv(out / "gap_summary.csv")
    baseline = (
        pd.read_csv(ARCHIVE / "tycho/origins.csv.gz", dtype={"mask": str})
        .query("split=='validation' and method=='grid_gru'")
        .set_index(KEY)
        .sort_index()
    )
    mask = (
        pd.DataFrame(
            [
                {
                    **{k: r[k] for k in KEY},
                    "mask": "".join(np.where(np.isfinite(r["x"]), "1", "0")),
                }
                for r in rows
                if r["split"] == "validation"
            ]
        )
        .set_index(KEY)
        .sort_index()
    )
    pd.testing.assert_series_equal(mask["mask"], baseline["mask"])
    results = []
    costs = []
    for method in DESIGN["methods"]:
        if method == "linear":
            encode = features
        else:
            encode = encoder({x.tobytes(): z for x, z in zip(histories, fills[method])})
        for seed in DESIGN["seeds"]:
            CONFIG["seed"] = seed
            pred, cost = train_predict(rows, "grid_gru", feature_fn=encode)
            frame = predictions(rows, pred, method, seed)
            cases = frame.set_index(KEY).sort_index()
            pd.testing.assert_series_equal(cases.targets, baseline.targets)
            if method == "linear" and seed == 8803:
                np.testing.assert_allclose(
                    cases.mae, baseline.mae, atol=1e-4, rtol=1e-5
                )
            costs.append(dict(method=method, seed=seed, **cost))
            results.append(frame)
    all_rows = pd.concat(results)
    all_rows.to_csv(out / "validation_origins.csv.gz", index=False)
    pd.DataFrame(costs).to_csv(out / "gru_cost.csv", index=False)
    pd.DataFrame.from_dict(bolt.cost, orient="index").to_csv(out / "chronos_cost.csv")
    w = all_rows.pivot(index=["seed"] + KEY, columns="method", values="mae")
    assert w.notna().all().all()
    w["bi_minus_linear"] = w.bidirectional - w.linear
    w["bi_minus_left"] = w.bidirectional - w.left
    s = w.groupby(["seed", "condition", "stream"]).mean()
    s.to_csv(out / "state_pairs.csv")
    scores = s.groupby(["seed", "condition"]).mean()
    scores.to_csv(out / "scores.csv")
    byseed = scores.groupby("seed").mean()
    byseed.to_csv(out / "by_seed.csv")
    sparse = scores.groupby("condition").mean().drop("native")
    gate = bool(
        (byseed.bi_minus_linear < 0).all() and (sparse.bi_minus_linear < 0).sum() >= 2
    )
    (out / "decision.json").write_text(
        json.dumps(
            dict(
                advance=gate,
                criterion=DESIGN["advance"],
                windows_per_condition=len(baseline) // 4,
                states=baseline.index.get_level_values("stream").nunique(),
                design=DESIGN,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
