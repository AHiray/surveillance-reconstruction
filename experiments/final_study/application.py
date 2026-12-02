"""Frozen paired CDC forecasting application."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from scipy.linalg import toeplitz

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "residual_process"))
import experiment as method

W = 56
H = 14
METHODS = ["raw", "linear", "chord_same_edges", "bidirectional", "joint", "persistence"]
END = pd.Timestamp("2026-10-27")


def windows(obs, selected):
    dates = pd.date_range("2023-11-07", END)
    xs, labels, audit = [], [], []
    for site in selected:
        g = obs[obs.stream_id == site].set_index("date").reindex(dates)
        series = g.y.to_numpy(float)
        exact = g.label_exact.eq(1).to_numpy()
        for t in range(dates.get_loc("2024-01-01"), len(dates) - H, 28):
            dt = dates[t]
            if dt.year == 2024 and dates[t + H].year != 2024:
                continue
            x = series[t - W + 1 : t + 1].copy()
            mask = exact[t + 1 : t + H + 1].copy()
            used = np.isfinite(x).sum() >= 3 and mask.any()
            audit.append(
                (
                    site,
                    str(dt.date()),
                    np.isfinite(x).sum(),
                    int(mask.sum()),
                    bool(used),
                )
            )
            if not used:
                continue
            w = len(xs)
            xs.append(x)
            for h in np.flatnonzero(mask):
                labels.append(
                    (
                        w,
                        site,
                        str(dt.date()),
                        h + 1,
                        str(dates[t + 1 + h].date()),
                        series[t + 1 + h],
                    )
                )
    return (
        np.asarray(xs),
        pd.DataFrame(
            labels, columns="window site origin lead target_date truth".split()
        ),
        pd.DataFrame(
            audit, columns="site origin history_reports exact_targets used".split()
        ),
    )


def fills(model, xs, K):
    w, h = np.where(np.isnan(xs))
    q = pd.DataFrame(dict(window=w, t=h))
    interior = method.reconstruct(
        model, xs, q, dict(joint=(K, False), bidirectional=(np.eye(W), False))
    )
    data = {name: xs.copy() for name in METHODS[:5]}
    contexts = []
    for x in xs:
        o = np.flatnonzero(np.isfinite(x))
        contexts.extend([x[o[0] : o[-1] + 1], x[o[0] : o[-1] + 1][::-1]])
    fc = method.Forecasts(model, contexts)
    for i, x in enumerate(xs):
        o = np.flatnonzero(np.isfinite(x))
        first, last = o[0], o[-1]
        y = np.interp(np.arange(W), o, x[o])
        data["linear"][i] = y
        y[:first] = fc[contexts[2 * i + 1]][0][:first][::-1].clip(0)
        y[last + 1 :] = fc[contexts[2 * i]][0][: W - last - 1].clip(0)
        for name in ["chord_same_edges", "bidirectional", "joint"]:
            data[name][i] = y
    for name, v in interior.items():
        ids = np.isfinite(v)
        data[name][w[ids], h[ids]] = v[ids]
    seen = np.isfinite(xs)
    for name, mat in data.items():
        np.testing.assert_array_equal(mat[seen], xs[seen])
        if name != "raw":
            assert np.isfinite(mat).all()
    return data


def forecast(model, x):
    return np.concatenate(
        [
            model.predict(
                torch.as_tensor(x[i : i + 128], dtype=torch.float32),
                prediction_length=H,
            )[:, 4]
            .numpy()
            .clip(0)
            for i in range(0, len(x), 128)
        ]
    )


def summarize(df):
    rows, pairs, sites = [], [], []
    for period, p in [
        ("all", df),
        ("2024", df[df.origin < "2025"]),
        ("2025+", df[df.origin >= "2025"]),
    ]:
        if p.empty:
            continue
        err = p[METHODS].sub(p.truth, axis=0)
        keys = [p.site, p.window]
        ae = err.abs().groupby(keys).mean().groupby("site").mean()
        se = err.pow(2).groupby(keys).mean().groupby("site").mean()
        sites.append(ae.assign(period=period).reset_index())
        for m in METHODS:
            rows.append(
                dict(
                    period=period,
                    method=m,
                    mae=ae[m].mean(),
                    rmse=np.sqrt(se[m]).mean(),
                    sites=len(ae),
                    origins=p.window.nunique(),
                    target_days=len(p),
                    coverage=p[m].notna().mean(),
                )
            )
        for m in METHODS:
            if m == "joint":
                continue
            delta = ae.joint - ae[m]
            boot = (
                np.random.default_rng(37).choice(delta, (4000, len(delta))).mean(axis=1)
            )
            pairs.append(
                dict(
                    period=period,
                    reference=m,
                    joint_minus_reference=delta.mean(),
                    low=np.quantile(boot, 0.025),
                    high=np.quantile(boot, 0.975),
                    wins=(delta < 0).sum(),
                    sites=len(delta),
                )
            )
    return pd.DataFrame(rows), pd.DataFrame(pairs), pd.concat(sites, ignore_index=True)


def run(dest, snap, smoke):
    dest.mkdir(parents=True, exist_ok=False)
    path = snap / "observations.csv.gz"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == json.loads((snap / "manifest.json").read_text())["sha256"]
    )
    selected = [
        s["stream_id"] for s in json.loads((snap / "selection.json").read_text())
    ]
    p = pd.read_csv(method.ARCH / "cdc_points.csv.gz")
    assert {s.split("_")[1] for s in selected}.isdisjoint(
        {s.split("_")[1] for s in p.series}
    )
    train = p.query("split=='train'").copy()
    assert (
        pd.to_datetime(train.start) + pd.Timedelta(days=W - 1)
        < pd.Timestamp("2024-01-01")
    ).all()
    xs, df, audit = windows(pd.read_csv(path, parse_dates=["date"]), selected)
    assert len(df) > 0
    model = method.prev.BaseChronosPipeline.from_pretrained(
        str(method.old.ROOT / "models/chronos-bolt-small"),
        device_map="cuda" if torch.cuda.is_available() else "cpu",
        torch_dtype=torch.float32,
    )
    if smoke:
        xs = xs[:2]
        df = df[df.window < len(xs)].copy()
        train = train[train.window.isin(train.window.unique()[:32])]
    ts = time.perf_counter()
    with patch.object(method, "WIDTH", W):
        rho, n = method.train_kernel(
            model, np.load(method.ARCH / "cdc_inputs.npz")["inputs"], train
        )
        K = 0.95 * toeplitz(rho) + 0.05 * np.eye(W)
        chol = np.linalg.cholesky(K)
        reconstructed = fills(model, xs, K)
    for name, x in reconstructed.items():
        df[name] = forecast(model, x)[df.window, df.lead - 1]
    last = np.array([x[np.isfinite(x)][-1] for x in xs])
    df["persistence"] = last[df.window]
    assert np.isfinite(df[METHODS].values).all()
    df.to_csv(dest / "forecasts.csv.gz", index=False)
    np.savez_compressed(dest / "inputs.npz", **reconstructed)
    audit.to_csv(dest / "audit.csv", index=False)
    scores, pairs, sites = summarize(df)
    for table, name in [(scores, "scores"), (pairs, "pairs"), (sites, "site_mae")]:
        table.to_csv(dest / f"{name}.csv", index=False)
    (dest / "fit.json").write_text(
        json.dumps(
            dict(
                rho=rho.tolist(),
                shrink=0.05,
                paths=n,
                train_sites=sorted(train.series.unique()),
                training_tiles=len(train[["series", "start"]].drop_duplicates()),
                min_cholesky_diagonal=float(np.diag(chol).min()),
                runtime_seconds=time.perf_counter() - ts,
            ),
            indent=2,
        )
    )
    print(scores[scores.period == "all"].round(5).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dest", type=Path)
    ap.add_argument("--snapshot", type=Path, default=HERE / "snapshot")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    run(a.dest, a.snapshot, a.smoke)
