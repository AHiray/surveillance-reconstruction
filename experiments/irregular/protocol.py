"""Fixed outcome panel and history-only observation interventions."""

from pathlib import Path
import gzip
import hashlib
import json

import numpy as np
import pandas as pd

from wastewater_fgr.forecasting import observation_mask

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())


def source(dataset):
    cfg = CONFIG[dataset]
    grid = pd.date_range(cfg["start"], cfg["end"], freq=cfg["freq"])
    if dataset == "cdc":
        path = Path(__file__).with_name("inputs") / "cdc_observations.csv.gz"
        df = pd.read_csv(path, usecols=["date", "stream_id", "y", "label_exact"])
    else:
        path = ROOT / "ProjectTycho_Level2_v1.1.0/ProjectTycho_Level2_v1.1.0.csv"
        chunks = []
        for frame in pd.read_csv(
            path, encoding="latin1", chunksize=200000, low_memory=False
        ):
            chunks.append(
                frame.loc[
                    (frame.country == "US")
                    & (frame.loc_type == "STATE")
                    & (frame.disease == "MEASLES")
                    & (frame[" event"] == "CASES"),
                    ["from_date", "to_date", "state", "number"],
                ]
            )
        df = pd.concat(chunks).rename(
            columns={"state": "stream_id", "number": "y", "to_date": "date"}
        )
        end = pd.to_datetime(df.date)
        df["y"] = pd.to_numeric(df.y, errors="coerce")
        df = df[
            (end.dt.weekday == 5)
            & ((end - pd.to_datetime(df.from_date)).dt.days == 6)
            & df.y.ge(0)
            & df.y.mod(1).eq(0)
        ].drop_duplicates(["stream_id", "date", "y"])
        df = df[~df.duplicated(["stream_id", "date"], keep=False)].copy()
        df["label_exact"] = True
    df["date"] = pd.to_datetime(df.date)
    df = df[df.date.isin(grid)]
    train = df[df.date < cfg["validation"]]
    counts = (
        train.groupby("stream_id")
        .size()
        .sort_index()
        .sort_values(ascending=False, kind="stable")
    )
    if dataset == "tycho":
        counts = counts[
            counts >= (grid < cfg["validation"]).sum() * cfg["min_training_coverage"]
        ].head(cfg["max_series"])
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return (
        grid,
        {
            s: df[df.stream_id == s].set_index("date").reindex(grid)
            for s in counts.index
        },
        digest,
    )


def history(series, origin, length):
    return series[origin - length + 1 : origin + 1].copy()


def masked(x, dataset, condition, stream, origin):
    positions = np.flatnonzero(np.isfinite(x))
    n = len(positions)
    kept = int(np.ceil(CONFIG["retain"] * n))
    if CONFIG["retain"] != 0.5:
        raise ValueError("Alternating regular sampling requires 50% retention")
    seed = CONFIG["seed"]
    if condition == "native" or not n:
        return x.copy()
    phase = origin // CONFIG[dataset]["stride"]
    rng = np.random.default_rng(
        int.from_bytes(
            hashlib.sha256(f"{seed}/{stream}/{origin}/{condition}".encode()).digest()[
                :8
            ],
            "little",
        )
    )
    if condition == "regular":
        chosen = positions[(2 * np.arange(kept) + phase % 2) % n]
    elif condition == "random":
        chosen = rng.choice(positions, kept, replace=False)
    elif condition == "block":
        start = rng.integers(kept + 1)
        chosen = np.r_[positions[:start], positions[start + n - kept :]]
    else:
        raise ValueError(condition)
    output = np.full_like(x, np.nan)
    output[chosen] = x[chosen]
    return output


def panel(dataset, grid, streams):
    cfg = CONFIG[dataset]
    length, horizon = cfg["history"], cfg["horizon"]
    rows, audit = [], []
    period = np.where(
        grid < cfg["validation"],
        "train",
        np.where(grid < cfg["test"], "validation", "test"),
    )
    for stream, frame in streams.items():
        values = frame.y.to_numpy(float)
        exact = frame.label_exact.eq(1).to_numpy()
        observed = np.flatnonzero(np.isfinite(values))
        permanent = {}
        if "weekly" in cfg["conditions"]:
            for cond in cfg["conditions"]:
                mask = np.zeros(len(values), bool)
                mask[observed] = observation_mask(
                    np.array([grid[i].toordinal() for i in observed]), cond, 0, stream
                )
                permanent[cond] = mask
        counts = dict.fromkeys(("train", "validation", "test"), 0)
        for t in range(length - 1, len(values) - horizon, cfg["stride"]):
            split = period[t]
            if period[t + horizon] != split:
                continue
            raw = history(values, t, length)
            target = values[t + 1 : t + horizon + 1].copy()
            target[~exact[t + 1 : t + horizon + 1]] = np.nan
            if np.isfinite(raw).sum() < 3 or not np.isfinite(target).any():
                continue
            counts[split] += 1
            for cond in cfg["conditions"]:
                if permanent:
                    x = np.where(history(permanent[cond], t, length), raw, np.nan)
                else:
                    x = masked(raw, dataset, cond, stream, t)
                rows.append(
                    dict(
                        stream=stream,
                        origin=grid[t].date().isoformat(),
                        split=split,
                        condition=cond,
                        x=x,
                        truth=target,
                        raw=raw,
                        exact=history(exact, t, length),
                    )
                )
        for split, n in counts.items():
            p = period == split
            if not p.any():
                continue
            valid = p & np.isfinite(values)
            audit.append(
                dict(
                    stream=stream,
                    split=split,
                    start=str(grid[p][0].date()),
                    end=str(grid[p][-1].date()),
                    first_report=str(grid[valid][0].date()) if valid.any() else "",
                    last_report=str(grid[valid][-1].date()) if valid.any() else "",
                    grid=len(grid[p]),
                    observed=valid.sum(),
                    coverage=valid.sum() / p.sum(),
                    zeros=((values == 0) & valid & exact).sum(),
                    censored=(valid & ~exact).sum(),
                    origins=n,
                )
            )
    return rows, pd.DataFrame(audit)
