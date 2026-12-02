"""Paired masked-observation benchmark. Run from the repository root."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/irregular"))
from protocol import CONFIG, source

METHODS = [
    "linear",
    "pchip",
    "kalman",
    "forward",
    "bidirectional",
    "corrected",
    "moment",
]
CONDITIONS = ["regular", "random", "internal_block", "leading", "trailing"]
SEEDS = [37, 89]
PERIODS = {
    "tycho": [("1940", "1950"), ("1950", "1952"), ("1962", "1964")],
    "cdc": [("2020", "2024"), ("2024", "2025"), ("2025", "2027")],
}


def stable(s):
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "little")


def mask(observed, rate, condition, key, seed):
    n = len(observed)
    k = max(1, round(rate * n))
    rng = np.random.default_rng(stable(key + str(seed)))
    if condition == "regular":
        ranks = ((np.arange(k) * n // k) + rng.integers(n)) % n
    elif condition == "random":
        ranks = rng.choice(n, k, replace=False)
    else:
        start = {"leading": 0, "trailing": n - k}.get(condition)
        if start is None:
            start = rng.integers(1, n - k)
        ranks = np.arange(start, start + k)
    return np.sort(observed[ranks])


def panel(dataset, smoke):
    if dataset == "tycho":
        CONFIG[dataset]["end"] = "1963-12-31"
    dates, streams, sha = source(dataset)
    streams = dict(sorted(streams.items(), key=lambda item: stable(item[0])))
    hold = set(list(streams)[: max(1, len(streams) // 4)])
    rows, inputs = [], []
    width = CONFIG[dataset]["history"]
    for split, (start, stop) in zip(["train", "validation", "test"], PERIODS[dataset]):
        idx = np.flatnonzero((dates >= start) & (dates < stop))
        for sid, frame in streams.items():
            if split != "test" and sid in hold:
                continue
            if smoke and sid not in list(streams)[:1] + list(streams)[-1:]:
                continue
            exact = frame.y.where(frame.label_exact.eq(1)).to_numpy(float)
            starts = [
                i
                for i in idx[::width]
                if i + width - 1 <= idx[-1]
                and np.isfinite(exact[i : i + width]).sum() >= 6
            ]
            # Bound runtime per stream without choosing windows on signal magnitude.
            for j in np.linspace(
                0, len(starts) - 1, min(1 if smoke else 5, len(starts)), dtype=int
            ):
                i = starts[j]
                raw = exact[i : i + width]
                obs = np.flatnonzero(np.isfinite(raw))
                for rate in [0.25, 0.5]:
                    for cond in CONDITIONS:
                        for seed in (
                            SEEDS[:1] if cond in ("leading", "trailing") else SEEDS
                        ):
                            hidden = mask(obs, rate, cond, sid + str(dates[i]), seed)
                            x = raw.copy()
                            x[hidden] = np.nan
                            w = len(inputs)
                            inputs.append(x)
                            for h in hidden:
                                rows.append(
                                    (
                                        w,
                                        sid,
                                        split,
                                        sid in hold,
                                        str(dates[i].date()),
                                        rate,
                                        cond,
                                        seed,
                                        h,
                                        raw[h],
                                        len(obs),
                                    )
                                )
    cols = (
        "window series split withheld start rate condition seed t truth n_exact".split()
    )
    return (
        np.array(inputs),
        pd.DataFrame(rows, columns=cols),
        dict(sha256=sha, withheld=sorted(hold)),
    )


def smoother(x):
    # Random-walk local level with diffuse prior; solve the Gaussian smoother's
    # tridiagonal normal equations, observation noise variance set to one.
    from scipy.linalg import solve_banded

    visible = np.isfinite(x)
    penalty = 1 / CONFIG["kalman_q_over_r"]
    diag = visible.astype(float) + 2 * penalty
    diag[[0, -1]] -= penalty
    band = np.zeros((3, len(x)))
    band[0, 1:] = band[2, :-1] = -penalty
    band[1] = diag
    return solve_banded((1, 1), band, np.nan_to_num(x))


def reconstruct(inputs, models):
    import torch

    bolt, moment, device = models
    n, width = inputs.shape
    t = np.arange(width)
    out = {m: np.empty_like(inputs) for m in METHODS}
    # Cache identical contexts across masks and adjacent points of each gap.
    cache = {}

    def context_id(x):
        x = np.asarray(x, dtype=np.float32)
        key = x.tobytes()
        return cache.setdefault(key, len(cache))

    tasks = []
    for w, x in enumerate(inputs):
        o = np.flatnonzero(np.isfinite(x))
        lin = np.interp(t, o, x[o])
        out["linear"][w] = lin
        out["pchip"][w] = PchipInterpolator(o, x[o])(t.clip(o[0], o[-1]))
        out["kalman"][w] = smoother(x)
        for a, b in zip(np.r_[-1, o], np.r_[o, width]):
            if b - a < 2:
                continue
            f = context_id(x[o[0] : a + 1]) if a >= 0 else None
            r = context_id(x[b : o[-1] + 1][::-1]) if b < width else None
            tasks.append((w, a, b, f, r))
    preds = []
    keys = list(cache)
    with torch.inference_mode():
        for i in range(0, len(keys), 192):
            group = keys[i : i + 192]
            batch = np.full((len(group), width), np.nan, np.float32)
            for j, key in enumerate(group):
                v = np.frombuffer(key, np.float32)
                batch[j, -len(v) :] = v
            preds.extend(
                bolt.predict(torch.from_numpy(batch), prediction_length=width)[
                    :, 4
                ].numpy()
            )
        for i in range(0, n, 64):
            batch = inputs[i : i + 64]
            data = torch.zeros(len(batch), 512, device=device)
            # Right pad to full patch and align window start to a patch edge.
            data[:, :width] = torch.as_tensor(np.nan_to_num(batch), device=device)
            vis = torch.zeros_like(data, dtype=torch.long)
            vis[:, :width] = torch.as_tensor(np.isfinite(batch), device=device)
            support = torch.zeros_like(vis)
            support[:, : ((width + 7) // 8) * 8] = 1
            val = moment.reconstruction(
                x_enc=data[:, None], input_mask=support, mask=vis
            )
            out["moment"][i : i + 64] = val.reconstruction[:, 0, :width].cpu().numpy()
    for w, a, b, fi, ri in tasks:
        h = np.arange(a + 1, b)
        lin = out["linear"][w, h]
        f = preds[fi][h - a - 1] if fi is not None else lin
        r = preds[ri][b - h - 1] if ri is not None else lin
        out["forward"][w, h] = f
        if fi is None or ri is None:
            both = correct = r if fi is None else f
        else:
            z = (h - a) / (b - a)
            both = (1 - z) * f + z * r
            correct = both + z * (1 - z) * (
                inputs[w, b]
                - preds[fi][b - a - 1]
                + inputs[w, a]
                - preds[ri][b - a - 1]
            )
        out["bidirectional"][w, h] = both
        out["corrected"][w, h] = correct
    for arr in out.values():
        np.maximum(arr, 0, out=arr)
        np.copyto(arr, inputs, where=np.isfinite(inputs))
        assert np.isfinite(arr).all()
    return out


def adapter(df, names):
    # Convex combination fitted on train-only artificial targets, macro-site MAE.
    train = df.loc[df.split.eq("train")]
    weight = 1 / train.groupby("series").truth.transform("size").to_numpy()
    weight /= weight.sum()
    X = train[names].to_numpy()
    y = train.truth.to_numpy()

    def loss(w):
        return weight @ np.abs(X @ w - y)

    fit = minimize(
        loss,
        np.ones(len(names)) / len(names),
        method="SLSQP",
        bounds=[(0, 1)] * len(names),
        constraints=[dict(type="eq", fun=lambda w: w.sum() - 1)],
        options=dict(ftol=1e-10, maxiter=200),
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return df[names].to_numpy() @ fit.x, dict(zip(names, fit.x))


def run(args):
    import torch
    from chronos import BaseChronosPipeline
    from momentfm import MOMENTPipeline

    dst = Path(args.output)
    dst.mkdir(parents=True, exist_ok=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bolt = BaseChronosPipeline.from_pretrained(
        str(ROOT / "models/chronos-bolt-small"),
        device_map=device,
        torch_dtype=torch.float32,
    )
    moment = MOMENTPipeline.from_pretrained(os.environ["MOMENT_PATH"]).to(device).eval()
    for ds in args.datasets:
        inputs, df, meta = panel(ds, args.smoke)
        out = reconstruct(inputs, (bolt, moment, device))
        for m, val in out.items():
            df[m] = val[df.window, df.t]
        for m, names in {
            "adapter": ["linear", "pchip", "kalman", "corrected"],
            "adapter_no_bolt": ["linear", "pchip", "kalman"],
        }.items():
            df[m], meta[m] = adapter(df, names)
        df.to_csv(dst / f"{ds}_points.csv.gz", index=False)
        np.savez_compressed(dst / f"{ds}_inputs.npz", inputs=inputs)
        (dst / f"{ds}_design.json").write_text(json.dumps(meta, indent=2))
        print(ds, len(df), len(inputs), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--output", required=True)
    p.add_argument("--datasets", nargs="+", default=["tycho", "cdc"], choices=PERIODS)
    run(p.parse_args())
