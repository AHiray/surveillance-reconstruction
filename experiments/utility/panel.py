"""Controlled mask replay with frozen route specifications and prefix-only backtests."""

import argparse
import json
import hashlib
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from features import features, dynamics
from oracle import HERE, ROUTES, metrics, vector

sys.path.insert(0, str(ROUTES))
from controls import CONFIG, load
from models import train_predict

DESIGN = json.loads((HERE / "design.json").read_text())
PRIMARY = ["regular", "random", "block"]


def masks(raw, base, domain, stream, origin):
    pos, rates = dynamics(raw, domain)
    n = len(pos)
    keep = (n + 1) // 2
    drop = n - keep

    def masked(keep_pos):
        x = np.full_like(raw, np.nan)
        x[keep_pos] = raw[keep_pos]
        return x

    yield "native", 0, raw
    for cond in PRIMARY:
        yield cond, 0, base[cond]
        for j, seed in enumerate(DESIGN["mask_seeds"][1:], 1):
            rng = np.random.default_rng(
                int.from_bytes(
                    hashlib.sha256(
                        f"{seed}/{origin}/{stream}/{cond}".encode()
                    ).digest()[:8],
                    "little",
                )
            )
            if cond == "regular":
                if j == 2:
                    continue
                phase = (
                    int(not np.isfinite(base[cond][pos[0]]))
                    if n % 2 == 0
                    else int(np.isfinite(base[cond][pos[1]]))
                )
                kept = pos[(2 * np.arange(keep) + (1 - phase)) % n]
            elif cond == "random":
                kept = rng.choice(pos, keep, replace=False)
            else:
                k = rng.integers(keep + 1)
                kept = np.r_[pos[:k], pos[k + drop :]]
            yield cond, j, masked(kept)
    change = np.convolve(rates, np.ones(drop) / drop, "valid")
    for cond, k in [
        ("near", keep),
        ("far", 0),
        ("fast", int(change.argmax())),
        ("calm", int(change.argmin())),
    ]:
        yield cond, 0, masked(np.r_[pos[:k], pos[k + drop :]])


def archive(domain):
    d = pd.read_csv(ROUTES / "controls/origins.csv.gz")
    d = d.query("protocol==@domain and method in ['grid_gru','time_gru']")
    table = {
        (r.seed, r.method, r.stream, r.origin, r.condition): vector(r.prediction)
        for r in d.itertuples()
    }
    if domain == "tycho":
        for r in pd.read_csv(
            ROUTES / "final/evaluation/new_tycho_predictions.csv.gz"
        ).itertuples():
            for method, v in [
                ("grid_gru", r.A_prediction),
                ("time_gru", r.B_prediction),
            ]:
                table[r.seed, method, r.stream, r.origin, r.condition] = vector(v)
    return table


def make(domain, smoke):
    rows = load(domain, "1959-12-31" if domain == "tycho" else None)
    fit = [r for r in rows if r["split"] in ("train", "validation")]
    by = {}
    for r in rows:
        if r["split"] == "test":
            by.setdefault((r["stream"], r["origin"]), {})[r["condition"]] = r
    pool = []
    index = {}
    windows = []
    counters = {}

    def add(x):
        key = x.tobytes()
        if key not in index:
            index[key] = len(pool)
            pool.append(
                dict(x=x, split="inference", stream="", truth=np.full(h, np.nan))
            )
        return index[key]

    is_tycho = domain == "tycho"
    h = 1 if is_tycho else 14
    for (stream, origin), cases in by.items():
        endpoint = (
            (pd.Timestamp(origin) + pd.Timedelta(days=7 if is_tycho else h))
            .date()
            .isoformat()
        )
        role = next(
            (
                s
                for s, (a, b) in DESIGN[domain].items()
                if a <= origin and endpoint <= b
            ),
            None,
        )
        if role is None:
            continue
        if smoke and (role == "fresh_test" or counters.get(role, 0) >= 8):
            continue
        counters[role] = counters.get(role, 0) + 1
        base = cases["native"]
        raw = base["raw"]
        truth = base["truth"]
        exact = base["exact"]
        pos, rates = dynamics(raw, domain)
        for cond, rep, x in masks(
            raw, {k: v["x"] for k, v in cases.items()}, domain, stream, origin
        ):
            retained = np.isfinite(x)
            if cond != "native":
                assert retained.sum() == (len(pos) + 1) // 2
            known = retained & exact
            back = []
            for u in range(len(x) - 1 - h, 1, -h):
                idx = np.flatnonzero(known[u + 1 : u + 1 + h])
                if not len(idx) or retained[: u + 1].sum() < 3:
                    continue
                prefix = np.full_like(x, np.nan)
                prefix[-u - 1 :] = x[: u + 1]
                back.append((add(prefix), idx, x[u + 1 + idx]))
                if len(back) == 3:
                    break
            observed = x[-(4 if is_tycho else 14) :][known[-(4 if is_tycho else 14) :]]
            endpoint_y = truth if is_tycho else truth[-7:]
            inv = (lambda a: a) if is_tycho else (lambda a: np.expm1(np.log(10) * a))
            baseline = np.median(inv(observed)) if len(observed) else np.nan
            label = (
                float(np.nanmedian(inv(endpoint_y)) > 1.25 * baseline)
                if baseline > 0 and np.isfinite(endpoint_y).any()
                else np.nan
            )
            hidden = ~retained[pos]
            windows.append(
                (
                    dict(
                        domain=domain,
                        role=role,
                        stream=stream,
                        origin=origin,
                        condition=cond,
                        rep=rep,
                        retained=retained.sum(),
                        posthoc_full_rate=rates.mean(),
                        posthoc_hidden_rate=(
                            rates[hidden].mean() if hidden.any() else np.nan
                        ),
                        baseline=baseline,
                        label=label,
                        mask="".join(np.where(retained, "1", "0")),
                        **features(x, domain),
                    ),
                    add(x),
                    back,
                    truth,
                )
            )
    return fit, pool, windows


def run(out, domain, smoke):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    fit, pool, windows = make(domain, smoke)
    old = archive(domain)
    for seed in DESIGN["model_seeds"][: 1 if smoke else 3]:
        CONFIG["seed"] = seed
        forecasts = []
        for model in ["grid_gru", "time_gru"]:
            cached = {}
            for meta, i, _, _ in windows:
                k = (seed, model, meta["stream"], meta["origin"], meta["condition"])
                if meta["rep"] == 0 and k in old:
                    cached[i] = old[k]
            ids = [i for i in range(len(pool)) if i not in cached]
            outputs, _ = train_predict(fit + [pool[i] for i in ids], model)
            for j, i in enumerate(ids):
                cached[i] = outputs[len(fit) + j].astype(float)
            forecasts.append(cached)
        results = []
        for meta, i, back, truth in windows:
            a, b = [f[i] for f in forecasts]
            hist = (
                np.mean(
                    [
                        np.abs(forecasts[0][k][idx] - y).mean()
                        - np.abs(forecasts[1][k][idx] - y).mean()
                        for k, idx, y in back
                    ]
                )
                if back
                else 0.0
            )
            end = slice(None) if domain == "tycho" else slice(-7, None)
            inv = (
                (lambda v: v)
                if domain == "tycho"
                else (lambda v: np.expm1(np.log(10) * v))
            )
            alerts = {
                f"{n}_alert": int(np.median(inv(z[end])) > 1.25 * meta["baseline"])
                for n, z in [("A", a), ("B", b), ("equal", (a + b) / 2)]
            }
            results.append(
                dict(
                    **meta,
                    seed=seed,
                    history_delta=hist,
                    n_history=len(back),
                    **metrics(truth, a, b),
                    **alerts,
                )
            )
        pd.DataFrame(results).to_csv(out / f"{seed}.csv.gz", index=False)
        print(domain, seed, len(windows), len(pool), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("domain", choices=["tycho", "cdc_matched"])
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    run(a.out, a.domain, a.smoke)
