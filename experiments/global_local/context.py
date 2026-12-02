"""Paired remote-context interventions for masked state-level measles reports."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "information"))
import information as prev
from score import errors

SEEDS = (37, 89, 137, 233, 389)
ARMS = (
    "original",
    "no_remote",
    "reverse",
    "mean",
    "climate",
    "shuffle",
    "phase_shuffle",
    "blocks",
)
RANDOM = ARMS[-3:]
PERIODS = {"pilot": [(1950, 1951)], "test": [(1979, 1981), (1982, 1984)]}


def window_data(y, a, n):
    return y[a - 104 : a], y[a + n : a + n + 8], y[a : a + n]


def panel(stage):
    old = json.loads((HERE.parent / "information/development/cohort.json").read_text())
    prev.CONFIG["tycho"].update(
        max_series=100,
        min_training_coverage=0,
        end="1951-12-31" if stage == "pilot" else "1984-12-31",
    )
    dates, series, sha = prev.source("tycho")
    assert sha == old["sha256"]
    targets = old["development" if stage == "pilot" else "final"]
    rows = []
    windows = []
    audit = []
    for first, last in PERIODS[stage]:
        for s in targets:
            y = series[s].y.where(series[s].label_exact.eq(1)).to_numpy(float)
            for yr in range(first, last + 1):
                for month in (1, 4, 7, 10):
                    a = dates.searchsorted(pd.Timestamp(yr, month, 1))
                    for n in (8, 12):
                        l, r, truth = window_data(y, a, n)
                        valid = (
                            len(r) == 8
                            and dates[a + n + 7].year <= last
                            and np.isfinite(l[-1])
                            and np.isfinite(r[0])
                            and np.isfinite(l[-26:]).sum() >= 4
                            and np.isfinite(l[:-26]).sum() >= 12
                            and np.isfinite(truth).sum() >= n // 2
                        )
                        audit.append(
                            (first, s, str(dates[a].date()), month, n, bool(valid))
                        )
                        if not valid:
                            continue
                        w = len(windows)
                        windows.append((l.copy(), r.copy(), n, a, s))
                        rows.extend(
                            (w, s, first, str(dates[a].date()), month, n, h, truth[h])
                            for h in np.flatnonzero(np.isfinite(truth))
                        )
    return (
        windows,
        pd.DataFrame(
            rows, columns="window series period start month gap h truth".split()
        ),
        pd.DataFrame(audit, columns="period series start month gap eligible".split()),
    )


def transform(l, a, s, arm, seed):
    x = l.copy()
    idx = np.flatnonzero(np.isfinite(x[:78]))
    y = x[idx]
    phase = ((a - 104 + idx) % 52) // 4
    rng = np.random.default_rng(
        int.from_bytes(
            hashlib.sha256(f"{s}/{a}/{arm}/{seed}".encode()).digest()[:8], "little"
        )
    )
    if arm == "no_remote":
        x[:78] = np.nan
    elif arm == "reverse":
        x[idx] = y[::-1]
    elif arm == "mean":
        x[idx] = y.mean()
    elif arm == "shuffle":
        x[idx] = rng.permutation(y)
    elif arm == "blocks":
        chunks = [y[j : j + 4] for j in range(0, len(y), 4)]
        x[idx] = np.concatenate([chunks[j] for j in rng.permutation(len(chunks))])
    elif arm in ("phase_shuffle", "climate"):
        for k in np.unique(phase):
            sel = phase == k
            x[idx[sel]] = (
                rng.permutation(y[sel]) if arm == "phase_shuffle" else y[sel].mean()
            )
    elif arm != "original":
        raise ValueError(arm)
    return x


def predict(model, sequences, h):
    return np.concatenate(
        [
            model.predict(
                torch.as_tensor(np.stack(sequences[i : i + 128]), dtype=torch.float32),
                prediction_length=h,
            )[:, 4].numpy()
            for i in range(0, len(sequences), 128)
        ]
    )


def seasonal(left, n, right):
    y = np.r_[left, np.full(n, np.nan), right]
    t = np.arange(len(y)) - len(left)
    X = np.stack(
        [fn(2 * np.pi * k * t / 52) for k in (1, 2) for fn in (np.sin, np.cos)], axis=1
    )
    return prev.smooth(y, X)[len(left) : len(left) + n].clip(0)


def run(stage, dest, pilot):
    dest.mkdir(parents=True, exist_ok=False)
    windows, labels, audit = panel(stage)
    audit.to_csv(dest / "audit.csv", index=False)
    if not windows:
        raise RuntimeError("No evaluable windows")
    model = prev.BaseChronosPipeline.from_pretrained(
        str(prev.ROOT / "models/chronos-bolt-small"),
        device_map="cuda" if torch.cuda.is_available() else "cpu",
        torch_dtype=torch.float32,
    )
    rs = predict(model, [r[::-1] for _, r, *_ in windows], 12)
    frames = []
    groups = list(labels.groupby("window", sort=True))
    for arm in ARMS:
        for seed in SEEDS if arm in RANDOM else [0]:
            inputs = [transform(l, a, s, arm, seed) for l, r, n, a, s in windows]
            fs = predict(model, inputs, 12)
            for w, q in groups:
                l, r, n, a, s = windows[w]
                z = (np.arange(n) + 1) / (n + 1)
                f = ((1 - z) * fs[w, :n] + z * rs[w, :n][::-1]).clip(0)
                v = seasonal(inputs[w], n, r)
                frames.append(
                    q.assign(arm=arm, seed=seed, chronos=f[q.h], seasonal=v[q.h])
                )
    p = pd.concat(frames, ignore_index=True)
    p.to_csv(dest / "points.csv.gz", index=False)
    if stage == "pilot":
        loss = {}
        for (arm, seed), g in p.groupby(["arm", "seed"]):
            loss.setdefault(arm, []).append(errors(g, "chronos").mean())
        vals = {k: pd.DataFrame(v).mean() for k, v in loss.items()}
        gain = vals["no_remote"] - vals["original"]
        frac = (
            (vals["no_remote"].mae - vals["shuffle"].mae) / gain.mae
            if gain.mae > 0
            else None
        )
        share = gain.level / gain.mse if gain.mse > 0 else None
        go = bool(
            frac is not None and share is not None and frac >= 0.5 and share > 0.5
        )
        (dest / "gate.json").write_text(
            json.dumps(
                dict(
                    original_mae_gain=gain.mae,
                    retention=frac,
                    level_share=share,
                    run_bridge=go,
                ),
                indent=2,
            )
        )
    else:
        go = json.loads((pilot / "gate.json").read_text())["run_bridge"]
    print(stage, len(windows), len(labels), "bridge gate passed", go, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=PERIODS)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--pilot", type=Path, default=HERE / "pilot")
    args = ap.parse_args()
    run(args.stage, args.dest, args.pilot)
