"""Paired interventions on information available to a retrospective reconstructor."""

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline
from scipy.linalg import solve_banded

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "irregular"))
from protocol import CONFIG, source

LENGTHS = (26, 52, 104, 156)
DEV = "CT IA NJ NY OH VA".split()
PERIODS = {"dev": [(1950, 1952)], "final": [(1974, 1976), (1976, 1978)]}


def data():
    CONFIG["tycho"].update(max_series=100, min_training_coverage=0, end="1977-12-31")
    dates, streams, sha = source("tycho")
    ranked = list(streams)
    targets = [s for s in ranked if s not in DEV][:16]
    donors = [s for s in ranked if s not in DEV + targets][:16]
    values = pd.DataFrame(
        {s: g.y.where(g.label_exact.eq(1)) for s, g in streams.items()}, index=dates
    )
    return values, dict(development=DEV, final=targets, donors=donors, sha256=sha)


def collect(values, cohort, stage):
    contexts = []
    cases = []
    audit = []
    for start, end in PERIODS[stage]:
        idx = np.flatnonzero((values.index >= str(start)) & (values.index < str(end)))
        for s in cohort["development" if stage == "dev" else "final"]:
            y = values[s].to_numpy()
            accepted = 0
            for j, i in enumerate(idx[::26]):
                if i + 25 > idx[-1]:
                    continue
                a = i + 6
                n = 8 + 4 * (j % 2)
                target = y[a : a + n].copy()
                left = y[a - 156 : a].copy()
                right = y[a + n : a + n + 8].copy()
                if not (
                    np.isfinite(left[-1])
                    and np.isfinite(right[0])
                    and np.isfinite(left[-26:]).sum() >= 4
                    and np.isfinite(target).sum() >= n // 2
                ):
                    continue
                accepted += 1
                # Separate donor pool. No scored series can enter another target's index.
                donors = values[cohort["donors"]].iloc[a - 104 : a + n + 8]
                hist = donors.iloc[:104]
                keep = (hist.count() >= 12) & (hist.std(ddof=0) > 0)
                z = (donors.loc[:, keep] - hist.loc[:, keep].mean()) / hist.loc[
                    :, keep
                ].std(ddof=0)
                peer = z.median(axis=1).fillna(0).to_numpy()
                count = z.count(axis=1).to_numpy()
                key = len(contexts)
                contexts.append((left, right, n, peer, count))
                for h in np.flatnonzero(np.isfinite(target)):
                    cases.append(
                        (key, s, start, str(values.index[a].date()), n, h, target[h])
                    )
            audit.append((s, start, accepted))
    return (
        contexts,
        pd.DataFrame(cases, columns="window series period start gap h truth".split()),
        pd.DataFrame(audit, columns=["series", "period", "windows"]),
    )


def forecast(model, contexts):
    batch = torch.as_tensor(np.stack(contexts), dtype=torch.float32)
    return model.predict(batch, prediction_length=12)[:, 4].numpy()


def smooth(y, X=None):
    mask = np.isfinite(y)
    diag = mask.astype(float) + 14
    diag[[0, -1]] -= 7
    band = np.zeros((3, len(y)))
    band[0, 1:] = band[2, :-1] = -7
    band[1] = diag

    def level(v):
        return solve_banded((1, 1), band, v * mask)

    yy = np.nan_to_num(y)
    base = level(yy)
    if X is None:
        return base
    # Profile out the local random-walk level, then solve the small ridge system.
    SX = np.column_stack([level(col) for col in X.T])
    precision = X[mask].T @ (X - SX)[mask] + np.eye(X.shape[1])
    beta = np.linalg.solve(precision, X[mask].T @ (yy - base)[mask])
    return base + (X - SX) @ beta


def estimate(ctx, length, forward, reverse, rev_remote=None):
    left, right, n, peer, count = ctx
    l = left[-length:]
    y = np.r_[l, np.full(n, np.nan), right]
    t = np.arange(len(y)) - length
    h = np.arange(n)
    z = (h + 1) / (n + 1)
    linear = (1 - z) * l[-1] + z * right[0]
    X = np.stack(
        [fn(2 * np.pi * k * t / 52) for k in (1, 2) for fn in (np.sin, np.cos)], axis=1
    )
    mid = slice(length, length + n)

    def blend(f):
        return ((1 - z) * f[:n] + z * reverse[:n][::-1]).clip(0)

    lag = np.stack(
        [
            np.where(
                (h - shift) >= -length,
                l[np.clip(length + h - shift, 0, length - 1)],
                np.nan,
            )
            for shift in (52, 104, 156)
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        seasonal = np.nanmean(lag, axis=0)
    out = dict(
        linear=linear,
        kalman=smooth(y)[mid].clip(0),
        fourier=smooth(y, X)[mid].clip(0),
        anniversary=np.where(np.isfinite(seasonal), seasonal, linear),
        lag_supported=np.isfinite(seasonal),
        forward=forward[:n].clip(0),
        chronos=blend(forward),
        left_reports=np.isfinite(l).sum(),
    )
    if length == 156:
        out["reversed_remote"] = blend(rev_remote)
    if length == 104:
        for name, f in [
            ("peer", peer),
            ("reversed_peer", np.r_[peer[:104], peer[mid][::-1], peer[104 + n :]]),
        ]:
            out[name] = smooth(y, np.column_stack([X, f]))[mid].clip(0)
        out["donor_count"] = count[mid]
    return out


def run(stage, dest):
    values, cohort = data()
    ctx, labels, audit = collect(values, cohort, stage)
    dest.mkdir(exist_ok=False, parents=True)
    (dest / "cohort.json").write_text(json.dumps(cohort, indent=2))
    audit.to_csv(dest / "audit.csv", index=False)
    if not ctx:
        raise ValueError("No eligible panel windows")
    model = BaseChronosPipeline.from_pretrained(
        str(ROOT / "models/chronos-bolt-small"),
        device_map="cuda" if torch.cuda.is_available() else "cpu",
        torch_dtype=torch.float32,
    )
    reverse = forecast(model, [r[::-1] for _, r, *_ in ctx])
    remote = forecast(model, [np.r_[l[:-26][::-1], l[-26:]] for l, *_ in ctx])
    dfs = []
    for length in LENGTHS:
        f = forecast(model, [l[-length:] for l, *_ in ctx])
        for i, g in labels.groupby("window"):
            est = estimate(ctx[i], length, f[i], reverse[i], remote[i])
            q = g.copy()
            for k, v in est.items():
                q[k] = v if np.isscalar(v) else v[g.h]
            dfs.append(q.assign(length=length))
    p = pd.concat(dfs, ignore_index=True)
    p.to_csv(dest / "points.csv.gz", index=False)
    print(stage, len(ctx), len(labels), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=PERIODS)
    ap.add_argument("dest", type=Path)
    args = ap.parse_args()
    run(args.stage, args.dest)
