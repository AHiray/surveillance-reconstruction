"""Complete a paired benchmark on both archived primary test panels."""

import argparse
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys
import os

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
DEV = EXP / "reconstruction/results"
PANEL = EXP / "residual_process/panel"
MAIN = ["mean", "linear", "pchip", "kalman", "gp", "moment", "process"]
ABLATION = ["forward", "bidirectional", "corrected", "process"]


@lru_cache(maxsize=12000)
def weights(indices, length, noise):
    # Ordinary kriging: GLS constant mean and posterior residual interpolation.
    t = np.arange(26)
    o = np.array(indices)
    r = np.sqrt(3) * np.abs(t[:, None] - o) / length
    cov = (1 + r) * np.exp(-r)
    fact = cho_factor(cov[o] + noise * np.eye(len(o)))
    w = cho_solve(fact, cov.T).T
    v = cho_solve(fact, np.ones(len(o)))
    return w + (1 - w.sum(axis=1, keepdims=True)) * v / v.sum()


def structures(x, p):
    w, t = p.window.to_numpy(), p.t.to_numpy()
    assert x.shape[1] == 26 and not p.duplicated(["window", "t"]).any()
    assert np.isnan(x[w, t]).all()
    visible = np.isfinite(x)
    left = np.maximum.accumulate(np.where(visible, np.arange(26), -1), axis=1)[w, t]
    right = np.minimum.accumulate(
        np.where(visible, np.arange(26), 26)[:, ::-1], axis=1
    )[:, ::-1][w, t]
    gap = np.where((left >= 0) & (right < 26), right - left - 1, 0)
    if "gap" in p:
        np.testing.assert_array_equal(gap, p.gap)
    return left, gap


def gp(x, p, length, noise):
    m = np.empty_like(x, dtype=float)
    for w in p.window.unique():
        o = np.flatnonzero(np.isfinite(x[w]))
        m[w] = weights(tuple(o), length, noise) @ x[w, o]
    return np.maximum(m[p.window, p.t], 0)


def select_gp(dest):
    x = np.load(DEV / "tycho_inputs.npz")["inputs"]
    points = pd.read_csv(DEV / "tycho_points.csv.gz")
    configs = list(product([1, 2, 4, 8, 16], [0.01, 0.1, 0.5, 1]))
    stages = []
    for split in ["train", "validation"]:
        p = points.loc[points.split == split].copy()
        _, g = structures(x, p)
        p = p.loc[g >= 8]
        records = []
        for length, noise in configs:
            error = (
                p.truth.sub(gp(x, p, length, noise))
                .abs()
                .groupby(p.series)
                .mean()
                .mean()
            )
            records.append(dict(split=split, length=length, noise=noise, mae=error))
        ranked = pd.DataFrame(records).sort_values("mae", kind="stable")
        stages.append(ranked)
        configs = list(
            ranked[["length", "noise"]].head(5).itertuples(index=False, name=None)
        )
    pd.concat(stages).to_csv(dest / "gp_selection.csv", index=False)
    return configs[0]


def run(dest):
    dest.mkdir(parents=True, exist_ok=False)
    length, noise = select_gp(dest)
    x = np.load(PANEL / "inputs.npz")["inputs"]
    p = pd.read_csv(PANEL / "final.csv.gz", dtype={"split": str})
    assert set(p.split) == {"1966", "1968"}
    p["left"], p["gap"] = structures(x, p)
    p["mean"] = np.nanmean(x, axis=1)[p.window]
    p["gp"] = gp(x, p, length, noise)
    p["forward"] = np.where(
        p.gap > 0, p.F.clip(lower=0), np.where(p.left < 0, p.linear, p.bidirectional)
    )
    import torch

    sys.path.insert(0, str(EXP / "conditioning"))
    from moment_external import MOMENTPipeline, reconstruct

    model = (
        MOMENTPipeline.from_pretrained(os.environ["MOMENT_PATH"])
        .to("cuda" if torch.cuda.is_available() else "cpu")
        .eval()
    )
    estimate = reconstruct(model, x)
    p["moment"] = estimate[p.window, p.t]
    names = list(dict.fromkeys(MAIN + ABLATION))
    assert np.isfinite(p[names]).all().all()
    p[
        [
            "split",
            "series",
            "start",
            "condition",
            "seed",
            "rate",
            "window",
            "t",
            "truth",
            "gap",
            "left",
        ]
        + names
    ].to_csv(dest / "predictions.csv.gz", index=False)
    rows = []
    for period, panel in p.groupby("split"):
        for subset, q in [("all", panel), ("long", panel.loc[panel.gap >= 8])]:
            err = q[names].sub(q.truth, axis=0)
            gaps = err.groupby([q.series, q.window, q.left]).mean()
            score = (
                pd.DataFrame(
                    dict(
                        mae=err.abs().groupby(q.series).mean().mean(),
                        rmse=err.pow(2).groupby(q.series).mean().pow(0.5).mean(),
                        level_mae=gaps.abs().groupby(level=0).mean().mean(),
                    )
                )
                .rename_axis("method")
                .reset_index()
            )
            rows.append(
                score.assign(
                    period=period,
                    subset=subset,
                    sites=q.series.nunique(),
                    windows=q.window.nunique(),
                    targets=len(q),
                    gaps=len(gaps),
                )
            )
    out = pd.concat(rows, ignore_index=True)
    archive = pd.read_csv(PANEL / "metrics.csv", dtype={"split": str}).rename(
        columns={"split": "period"}
    )
    audit = out.merge(archive, on=["period", "subset", "method"], validate="one_to_one")
    assert len(audit) == 4 * 6
    for k in ["mae", "rmse"]:
        np.testing.assert_allclose(audit[k + "_x"], audit[k + "_y"])
    out.to_csv(dest / "scores.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
