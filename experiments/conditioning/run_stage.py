"""Residual conditioning of frozen Chronos-Bolt, with immutable external panels."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline
from scipy.optimize import minimize
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "reconstruction"
sys.path.insert(0, str(PREV))
import run as old
import tune

ARCHIVE = PREV / "results"
NEW_SITES = HERE.parent / "routes/new_sites/observations.csv.gz"


def extend(ds, old_ids):
    width = old.CONFIG[ds]["history"]
    if ds == "tycho":
        old.CONFIG[ds].update(max_series=24, end="1965-12-31")
        grid, streams, _ = old.source(ds)
        periods = [("1962", "1964"), ("1964", "1966")]
    else:
        data = pd.read_csv(NEW_SITES, parse_dates=["date"])
        assert not (
            {s.split("_")[1] for s in data.stream_id}
            & {s.split("_")[1] for s in old_ids}
        )
        grid = pd.date_range("2024-01-01", "2026-10-27")
        streams = {
            s: g.set_index("date").reindex(grid) for s, g in data.groupby("stream_id")
        }
        periods = [("2024", "2025"), ("2025", "2027")]
    rows, inputs, audit = [], [], []
    for s, g in streams.items():
        raw = g.y.where(g.label_exact.eq(1)).to_numpy(float)
        for start, end in periods:
            if ds == "tycho" and s in old_ids and start == "1962":
                continue
            split = start + ("_original" if s in old_ids else "_additional")
            ix = np.flatnonzero((grid >= start) & (grid < end))
            starts = [
                i
                for i in ix[::width]
                if i + width <= ix[-1] + 1
                and np.isfinite(raw[i : i + width]).sum() >= 6
            ]
            sampled = [
                starts[j]
                for j in np.linspace(0, len(starts) - 1, min(5, len(starts)), dtype=int)
            ]
            audit.append((s, split, len(starts), len(sampled)))
            for i in sampled:
                obs = np.flatnonzero(np.isfinite(raw[i : i + width]))
                for rate in [0.25, 0.5]:
                    for cond in old.CONDITIONS:
                        seeds = (
                            old.SEEDS[:1]
                            if cond in ("leading", "trailing")
                            else old.SEEDS
                        )
                        for seed in seeds:
                            h = old.mask(obs, rate, cond, s + str(grid[i]), seed)
                            x = raw[i : i + width].copy()
                            x[h] = np.nan
                            w = len(inputs)
                            inputs.append(x)
                            rows.extend(
                                (
                                    w,
                                    s,
                                    split,
                                    str(grid[i].date()),
                                    rate,
                                    cond,
                                    seed,
                                    t,
                                    raw[i + t],
                                )
                                for t in h
                            )
    return (
        np.array(inputs),
        pd.DataFrame(
            rows,
            columns="window series split start rate condition seed t truth".split(),
        ),
        pd.DataFrame(audit, columns=["series", "split", "eligible", "sampled"]),
    )


def features(xs, points, bolt):
    # Only the mask coordinates enter this function. Hidden labels are never passed.
    jobs, cache = [], {}

    def key(arr):
        k = arr.astype("float32").tobytes()
        return cache.setdefault(k, len(cache))

    for w, g in points.groupby("window"):
        x = xs[w]
        obs = np.flatnonzero(np.isfinite(x))
        rough = np.mean(np.abs(np.diff(x[obs])) / np.diff(obs)) / (
            np.std(x[obs]) + 1e-7
        )
        t = g.t.to_numpy()
        assert np.isnan(x[t]).all()
        lin = np.interp(t, obs, x[obs])
        pc = PchipInterpolator(obs, x[obs])(np.clip(t, obs[0], obs[-1]))
        kal = old.smoother(x)[t]
        for i, h in enumerate(t):
            left, right = obs[obs < h], obs[obs > h]
            f = key(x[left[0] : left[-1] + 1]) if len(left) else None
            r = key(x[right[0] : right[-1] + 1][::-1]) if len(right) else None
            jobs.append(
                (w, h, left[::-1][:3], right[:3], f, r, rough, lin[i], pc[i], kal[i])
            )
    width = xs.shape[1]
    pred = []
    keys = list(cache)
    for i in range(0, len(keys), 192):
        group = keys[i : i + 192]
        batch = np.full((len(group), width), np.nan, np.float32)
        for j, k in enumerate(group):
            arr = np.frombuffer(k, np.float32)
            batch[j, -len(arr) :] = arr
        pred.extend(
            bolt.predict(torch.from_numpy(batch), prediction_length=width)[
                :, [1, 4, 7]
            ].numpy()
        )
    rows = []
    for w, h, left, right, f, r, rough, linear, pc, kal in jobs:
        x = xs[w]
        a = left[0] if len(left) else None
        b = right[0] if len(right) else None
        z, gap, e, m, n = 0.0, 0, 0.0, 0.0, 0
        diagnostic = [np.nan] * 4
        if a is None:
            base = pred[r][1, b - h - 1]
        elif b is None:
            base = pred[f][1, h - a - 1]
        else:
            D = b - a
            z = (h - a) / D
            gap = D - 1
            base = (1 - z) * pred[f][1, h - a - 1] + z * pred[r][1, b - h - 1]
            diagnostic = [pred[f][1, h - a - 1], pred[r][1, b - h - 1]]
            for ps, anchors, origin in [(pred[f], right, a), (pred[r], left, b)]:
                dist = np.abs(anchors - origin)
                lo, med, hi = ps[:, dist - 1]
                width_q = np.maximum(hi - lo, 1e-5)
                # Relative spread capped at 4x in either direction.
                weights = D / dist * np.clip(width_q[0] / width_q, 0.25, 4)
                residual = x[anchors] - med
                diagnostic.append(residual[0])
                e += residual[0]
                m += np.average(residual, weights=weights)
                n += len(anchors) - 1
        j = z * (1 - z)
        rows.append(
            (
                w,
                h,
                rough,
                gap,
                z,
                n,
                base,
                j * e,
                j * (m - e),
                linear,
                pc,
                kal,
                *diagnostic,
            )
        )
    df = pd.DataFrame(
        rows,
        columns="window t rough gap z extras raw endpoint innovation linear pchip kalman F R opposite_F opposite_R".split(),
    )
    df["bidirectional"] = df.raw.clip(lower=0)
    df["corrected"] = (df.raw + df.endpoint).clip(lower=0)
    df["multi"] = (df.raw + df.endpoint + df.innovation).clip(lower=0)
    return df


def matrix(d, extra):
    shape = np.stack(
        [np.ones(len(d)), np.minimum(d.gap, 16) / 16, np.minimum(d.rough, 2) / 2],
        axis=1,
    )
    vals = [shape * d.endpoint.to_numpy()[:, None]]
    if extra:
        vals.append(shape * d.innovation.to_numpy()[:, None])
    return np.concatenate(vals, axis=1)


def calibrate(train, extra):
    X = matrix(train, extra)
    y = (train.truth - train.raw).to_numpy()
    wt = 1 / train.groupby("series").truth.transform("size").to_numpy()
    wt /= wt.sum()
    # Bounded amplitude; very small fixed smoothing for the absolute-value objective.
    scale = max(np.median(abs(y)), 1e-6)

    def loss(beta):
        res = (X @ beta - y) / scale
        return wt @ np.sqrt(res**2 + 1e-6) + 0.001 * np.sum(beta**2)

    opt = minimize(
        loss, np.zeros(X.shape[1]), bounds=[(-3, 3)] * X.shape[1], method="L-BFGS-B"
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x


def archived(ds):
    p = pd.read_csv(ARCHIVE / f"{ds}_points.csv.gz")
    p = p.merge(
        pd.read_csv(ARCHIVE / f"{ds}_lora.csv.gz"),
        on=["window", "t"],
        validate="one_to_one",
    )
    return np.load(ARCHIVE / f"{ds}_inputs.npz")["inputs"], p


def lora(ds, x, p, device):
    model = BaseChronosPipeline.from_pretrained(
        str(old.ROOT / "models/chronos-bolt-small"),
        device_map=device,
        torch_dtype=torch.float32,
    ).model.eval()
    for mod in list(model.modules()):
        if all(
            isinstance(getattr(mod, k, None), torch.nn.Linear)
            for k in ("q", "v", "k", "o")
        ):
            for k in ("q", "v"):
                setattr(mod, k, tune.LowRank(getattr(mod, k)))
    weights = torch.load(
        ARCHIVE / f"{ds}_lora.pt", map_location=device, weights_only=True
    )
    assert set(weights) == {
        n for n, _ in model.named_parameters() if ".down." in n or ".up." in n
    }
    model.load_state_dict(weights, strict=False)
    enc = tune.encode(x, p, device)
    with torch.no_grad():
        return np.concatenate(
            [
                tune.predict(model, enc, idx).cpu().numpy()
                for idx in np.array_split(np.arange(len(p)), int(np.ceil(len(p) / 128)))
            ]
        )


def run(args):
    dest = Path(args.output)
    dest.mkdir(parents=True, exist_ok=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bolt = BaseChronosPipeline.from_pretrained(
        str(old.ROOT / "models/chronos-bolt-small"),
        device_map=device,
        torch_dtype=torch.float32,
    )
    for ds in ["tycho", "cdc"]:
        xs, p = archived(ds)
        if args.smoke:
            ids = p.query("split=='train'").window.unique()[:16]
            p = p[p.window.isin(ids)].copy()
        f = features(xs, p[["window", "t"]], bolt)
        merged = p.merge(
            f, on=["window", "t"], suffixes=("_old", ""), validate="one_to_one"
        )
        for name in ["linear", "kalman", "bidirectional", "corrected"]:
            np.testing.assert_allclose(
                merged[name], merged[name + "_old"], atol=0.002, rtol=2e-5
            )
        if args.smoke:
            print(ds, len(merged), "archived predictions reproduced")
            continue
        train = merged.query("split=='train' and gap>0")
        coefs = {
            k: calibrate(train, k == "adaptive").tolist()
            for k in ["endpoint_fit", "adaptive"]
        }

        def apply(d):
            for k, beta in coefs.items():
                d[k] = (d.raw + matrix(d, k == "adaptive") @ beta).clip(lower=0)
            d["hybrid"] = np.where(d.gap > 0, d.lora, d.bidirectional)
            return d

        apply(merged)
        valid = merged.query("split=='validation' and gap>0")
        candidates = ["corrected", "multi", "endpoint_fit", "adaptive"]
        scores = {
            m: float((valid[m] - valid.truth).abs().groupby(valid.series).mean().mean())
            for m in candidates
        }
        (dest / f"{ds}_fit.json").write_text(
            json.dumps(
                dict(
                    coefs=coefs, validation=scores, selected=min(scores, key=scores.get)
                ),
                indent=2,
            )
        )
        merged.to_csv(dest / f"{ds}_archive.csv.gz", index=False)
        x, ext, audit = extend(ds, set(p.series))
        audit.to_csv(dest / f"{ds}_external_audit.csv", index=False)
        ext = ext.merge(
            features(x, ext[["window", "t"]], bolt),
            on=["window", "t"],
            validate="one_to_one",
        )
        ext["lora"] = lora(ds, x, ext, device)
        apply(ext)
        ext.to_csv(dest / f"{ds}_external.csv.gz", index=False)
        np.savez_compressed(dest / f"{ds}_external_inputs.npz", inputs=x)
        print(ds, scores, len(ext), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
