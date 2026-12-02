"""Tycho dynamic-information study: fit on old states and lock external cohorts."""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.linalg import toeplitz

from oracle import HERE, PREV

sys.path.insert(0, str(PREV.parent))
import experiment as process

old = process.old
prev = process.prev
WIDTH = 26
PERIODS = [("1970", "1972"), ("1972", "1974")]


def model():
    return prev.BaseChronosPipeline.from_pretrained(
        str(old.ROOT / "models/chronos-bolt-small"),
        device_map="cuda",
        torch_dtype=torch.float32,
    )


def add_process(p, x, bolt):
    spec = json.loads((PREV / "model.json").read_text())
    a = spec["shrink"]
    K = (1 - a) * toeplitz(spec["rho"]) + a * np.eye(WIDTH)
    y = process.reconstruct(bolt, x, p[["window", "t"]], {"process": (K, False)})[
        "process"
    ]
    assert np.isfinite(y[p.gap > 0]).all()
    p["process"] = np.where(p.gap > 0, y, p.bidirectional)


def fit_probe(p, col):
    # Exact weighted median of the individual absolute-loss slope solutions.
    delta = p[col] - p.kalman
    q = p.loc[delta.abs() > 1e-10]
    r = ((q.truth - q.kalman) / delta.loc[q.index]).to_numpy()
    w = (delta.abs() / p.groupby("series").t.transform("size")).loc[q.index].to_numpy()
    order = np.argsort(r)
    return float(
        np.clip(r[order[np.searchsorted(w[order].cumsum(), w.sum() / 2)]], 0, 1)
    )


def augment(p, params):
    for name, col in [("chronos_probe", "process"), ("stat_probe", "linear")]:
        p[name] = p.kalman + params[name] * (p[col] - p.kalman)
    p["equal"] = (p.kalman + p.process) / 2
    return p


def prepare(dest):
    dest.mkdir(exist_ok=False, parents=True)
    df = (
        pd.read_csv(process.PREVIOUS / "tycho_archive.csv.gz")
        .query("split=='train' and gap>=8")
        .copy()
    )
    xs = np.load(process.ARCH / "tycho_inputs.npz")["inputs"]
    add_process(df, xs, model())
    coefs = {
        k: fit_probe(df, v)
        for k, v in [("chronos_probe", "process"), ("stat_probe", "linear")]
    }
    (dest / "fit.json").write_text(json.dumps(coefs, indent=2))
    augment(df, coefs).to_csv(dest / "train_long.csv.gz", index=False)


def data():
    path = old.ROOT / "ProjectTycho_Level2_v1.1.0/ProjectTycho_Level2_v1.1.0.csv"
    records = []
    for c in pd.read_csv(path, encoding="latin1", chunksize=200000, low_memory=False):
        c = c[
            (c.country == "US")
            & (c.loc_type == "STATE")
            & (c[" event"] == "CASES")
            & c.to_date.between("1960-01-01", "1973-12-31")
        ]
        records.append(c[["state", "disease", "from_date", "to_date", "number"]])
    d = pd.concat(records).rename(
        columns=dict(state="series", number="y", to_date="date")
    )
    d.date = pd.to_datetime(d.date)
    d.y = pd.to_numeric(d.y, errors="coerce")
    d = d[
        (d.date.dt.dayofweek == 5)
        & ((d.date - pd.to_datetime(d.from_date)).dt.days == 6)
        & (d.y >= 0)
        & (d.y % 1 == 0)
    ].drop_duplicates(["series", "date", "disease", "y"])
    return d[~d.duplicated(["series", "date", "disease"], keep=False)]


def cohorts(d, dest):
    early = d[d.date < "1966"]
    counts = early.groupby(["disease", "series"]).size()
    eligible = counts[
        counts >= 0.8 * len(pd.date_range("1960", "1965-12-31", freq="W-SAT"))
    ]
    ranks = (
        eligible.groupby(level=0)
        .size()
        .sort_index()
        .sort_values(ascending=False, kind="stable")
    )
    disease = ranks.drop("MEASLES", errors="ignore").index[0]
    selection = {}
    for name in ["MEASLES", disease]:
        selection[name] = (
            eligible.loc[name]
            .sort_index()
            .sort_values(ascending=False, kind="stable")
            .head(16)
            .index.tolist()
        )
    ranks.to_csv(dest / "qualification.csv", header=["eligible_series"])
    (dest / "cohorts.json").write_text(json.dumps(selection, indent=2))
    return selection


def tiles(d, selection):
    xs, rows, audit = [], [], []
    for disease, ids in selection.items():
        for s in ids:
            seq = d[(d.series == s) & (d.disease == disease)].set_index("date").y
            for start, stop in PERIODS:
                grid = pd.date_range(start, f"{int(stop)-1}-12-31", freq="W-SAT")
                vals = seq.reindex(grid).to_numpy(float)
                n = 0
                for i in range(0, len(grid) - WIDTH + 1, WIDTH):
                    raw = vals[i : i + WIDTH]
                    obs = np.flatnonzero(np.isfinite(raw))
                    if len(obs) < 6:
                        continue
                    n += 1
                    for cond in old.CONDITIONS:
                        for rate in [0.25, 0.5]:
                            for seed in (
                                old.SEEDS[:1]
                                if cond in ["leading", "trailing"]
                                else old.SEEDS
                            ):
                                h = old.mask(obs, rate, cond, s + str(grid[i]), seed)
                                x = raw.copy()
                                x[h] = np.nan
                                w = len(xs)
                                xs.append(x)
                                rows.extend(
                                    (
                                        w,
                                        t,
                                        s,
                                        grid[i].date(),
                                        disease,
                                        start,
                                        cond,
                                        rate,
                                        seed,
                                        raw[t],
                                    )
                                    for t in h
                                )
                audit.append((s, disease, start, n))
    cols = "window t series start disease split condition rate seed truth".split()
    return (
        np.array(xs),
        pd.DataFrame(rows, columns=cols),
        pd.DataFrame(audit, columns=["series", "disease", "split", "tiles"]),
    )


def predictions(p, x, bolt, params):
    f = prev.features(x, p[["window", "t"]], bolt)
    p = p.merge(f, on=["window", "t"], validate="one_to_one")
    coefs = json.loads((process.PREVIOUS / "tycho_fit.json").read_text())["coefs"][
        "adaptive"
    ]
    p["adaptive"] = (p.raw + prev.matrix(p, True) @ coefs).clip(lower=0)
    add_process(p, x, bolt)
    # Directional disagreement is not used to fit a weight; expose marginal uncertainty.
    jobs = [(w, *g) for w in p.window.unique() for g in process.directions(x[w])]
    forecasts = process.Forecasts(bolt, [c for _, _, _, l, r in jobs for c in (l, r)])
    spreads = np.full(x.shape, np.nan)
    for w, a, b, l, r in jobs:
        t = np.arange(a + 1, b)
        z = (t - a) / (b - a)
        spreads[w, t] = (1 - z) * forecasts[l][1][t - a - 1] + z * forecasts[r][1][
            b - t - 1
        ]
    p["relative_spread"] = spreads[p.window, p.t] / (1 + p.kalman)
    return augment(p, params)


def toy_panel():
    xs, rows = [], []
    for seed in range(128):
        rng = np.random.default_rng(seed + 5101)
        t = np.arange(WIDTH)
        base = rng.uniform(20, 120)
        latent = base * (
            1
            + 0.45
            * np.cos(2 * np.pi * t / rng.uniform(18, 35) + rng.uniform(0, 2 * np.pi))
        )
        y = rng.poisson(latent).astype(float)
        h = np.arange(8, 18)
        bump = base * 0.8 * np.sin(np.pi * (np.arange(10) + 1) / 11) ** 2
        x = y.copy()
        x[h] = np.nan
        xs.append(x)
        rows.extend(
            (seed, j, str(seed), latent[j], latent[j] + bump[k])
            for k, j in enumerate(h)
        )
    p = pd.DataFrame(rows, columns=["window", "t", "series", "wave", "pulse"])
    return np.array(xs), p


def final(dest):
    assert not (dest / "final.csv.gz").exists()
    params = json.loads((dest / "fit.json").read_text())
    d = data()
    selected = cohorts(d, dest)
    x, p, audit = tiles(d, selected)
    audit.to_csv(dest / "audit.csv", index=False)
    bolt = model()
    p = predictions(p, x, bolt, params)
    p.to_csv(dest / "final.csv.gz", index=False)
    np.savez_compressed(dest / "inputs.npz", inputs=x)
    sx, sp = toy_panel()
    predictions(sp, sx, bolt, params).to_csv(dest / "synthetic.csv.gz", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "final"])
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    (prepare if args.stage == "prepare" else final)(args.dest)
