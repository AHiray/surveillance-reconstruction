"""Conditional projection of pretrained forecast errors. Run from repository root."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.linalg import toeplitz

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "conditioning"))
import run_stage as prev

old = prev.old
ARCH = prev.ARCHIVE
PREVIOUS = HERE.parent / "conditioning/panel"
WIDTH = 26
SHRINK = (0.05, 0.25, 0.50)


class Forecasts:
    def __init__(self, model, contexts, center_model=None):
        keys = list(dict.fromkeys(c.astype("float32").tobytes() for c in contexts))
        self.values = {}
        for i in range(0, len(keys), 192):
            group = keys[i : i + 192]
            batch = np.full((len(group), WIDTH), np.nan, np.float32)
            for j, k in enumerate(group):
                c = np.frombuffer(k, np.float32)
                batch[j, -len(c) :] = c
            q = (
                model.predict(torch.from_numpy(batch), prediction_length=WIDTH)[
                    :, [1, 4, 7]
                ]
                .numpy()
                .astype(float)
            )
            centers = (
                q[:, 1]
                if center_model is None
                else center_model.predict(
                    torch.from_numpy(batch), prediction_length=WIDTH
                )[:, 4].numpy()
            )
            for k, med, (low, _, high) in zip(group, centers, q):
                self.values[k] = (med, np.maximum(1.0, (high - low) / 2))

    def __getitem__(self, context):
        return self.values[context.astype("float32").tobytes()]


def directions(x):
    o = np.flatnonzero(np.isfinite(x))
    for a, b in zip(o[:-1], o[1:]):
        if b > a + 1:
            yield a, b, x[o[0] : a + 1], x[b : o[-1] + 1][::-1]


def train_kernel(model, x, p):
    # Recover the original reports in TRAIN tiles only. Multiple masking replicas
    # of a tile provide different forecast inputs but the same underlying labels.
    jobs = {}
    for (site, start), tile in p.groupby(["series", "start"]):
        raw = x[tile.window.iloc[0]].copy()
        raw[tile.t] = tile.truth
        for w in tile.window.unique():
            for a, b, left, right in directions(x[w]):
                for side, origin, context, future in [
                    ("F", a, left, raw[a + 1 :]),
                    ("R", b, right, raw[:b][::-1]),
                ]:
                    jobs[(site, start, side, origin, context.tobytes())] = (
                        context,
                        future,
                    )
    pred = Forecasts(model, [c for c, _ in jobs.values()])
    moments = {}
    for (site, *_), (c, future) in jobs.items():
        mu, s = pred[c]
        r = np.zeros(WIDTH)
        n = len(future)
        r[:n] = np.nan_to_num((future - mu[:n]) / s[:n])
        moments.setdefault(site, np.zeros(WIDTH))
        moments[site] += np.correlate(r, r, "full")[WIDTH - 1 :]
    rho = np.mean([v / v[0] for v in moments.values()], axis=0)
    assert np.linalg.eigvalsh(toeplitz(rho)).min() > -1e-8
    return rho, len(jobs)


def reconstruct(model, x, points, kernels, center_model=None):
    # points consists solely of query coordinates. All condition sets use x only.
    jobs = [(w, *item) for w in points.window.unique() for item in directions(x[w])]
    fc = Forecasts(
        model, [c for _, _, _, left, right in jobs for c in (left, right)], center_model
    )
    arr = {m: np.full(x.shape, np.nan) for m in kernels}
    for w, a, b, left, right in jobs:
        obs = np.flatnonzero(np.isfinite(x[w]))
        hidden = np.arange(a + 1, b)
        for context, origin, observed, d, weight in [
            (left, a, obs[obs >= b], hidden - a, (b - hidden) / (b - a)),
            (right, b, obs[obs <= a][::-1], b - hidden, (hidden - a) / (b - a)),
        ]:
            med, s = fc[context]
            H = d - 1
            O = np.abs(observed - origin) - 1
            residual = (x[w, observed] - med[O]) / s[O]
            for name, (K, nearest) in kernels.items():
                anchors = O[:1] if nearest else O
                gain = K[np.ix_(H, anchors)] @ np.linalg.solve(
                    K[np.ix_(anchors, anchors)], residual[: len(anchors)]
                )
                y = weight * (med[H] + s[H] * gain)
                if origin == a:
                    arr[name][w, hidden] = y
                else:
                    arr[name][w, hidden] += y
    return {k: np.maximum(0, v[points.window, points.t]) for k, v in arr.items()}


def external():
    excluded = set(pd.read_csv(PREVIOUS / "tycho_external_audit.csv").series)
    old.CONFIG["tycho"].update(
        min_training_coverage=0.5, max_series=100, end="1969-12-31"
    )
    grid, streams, digest = old.source("tycho")
    rows, inputs, audit = [], [], []
    for s, g in streams.items():
        if s in excluded:
            continue
        vals = g.y.where(g.label_exact.eq(1)).to_numpy(float)
        for start, stop in [("1966", "1968"), ("1968", "1970")]:
            ix = np.flatnonzero((grid >= start) & (grid < stop))
            count = 0
            for i in ix[::WIDTH]:
                if i + WIDTH > ix[-1] + 1:
                    continue
                raw = vals[i : i + WIDTH]
                obs = np.flatnonzero(np.isfinite(raw))
                if len(obs) < 6:
                    continue
                count += 1
                for rate in [0.25, 0.5]:
                    for cond in old.CONDITIONS:
                        for seed in (
                            old.SEEDS[:1]
                            if cond in ("leading", "trailing")
                            else old.SEEDS
                        ):
                            h = old.mask(obs, rate, cond, s + str(grid[i]), seed)
                            x = raw.copy()
                            x[h] = np.nan
                            w = len(inputs)
                            inputs.append(x)
                            rows.extend(
                                (
                                    w,
                                    t,
                                    s,
                                    str(grid[i].date()),
                                    start,
                                    rate,
                                    cond,
                                    seed,
                                    raw[t],
                                )
                                for t in h
                            )
            audit.append((s, start, count))
    assert excluded.isdisjoint(row[2] for row in rows)
    return (
        np.array(inputs),
        pd.DataFrame(
            rows,
            columns="window t series start split rate condition seed truth".split(),
        ),
        pd.DataFrame(audit, columns=["series", "split", "tiles"]),
        digest,
    )


def add(p, x, model, kernels, center_model=None):
    vals = reconstruct(model, x, p[["window", "t"]], kernels, center_model)
    for m, v in vals.items():
        assert np.isfinite(v[p.gap > 0]).all() and np.isnan(v[p.gap == 0]).all()
        p[m] = np.where(p.gap > 0, v, p.bidirectional)
    if "diagonal" in kernels:
        np.testing.assert_allclose(p.diagonal, p.bidirectional, atol=0.001, rtol=2e-5)
    p["outside"] = False
    for w, g in p[p.gap > 0].groupby("window"):
        obs = np.flatnonzero(np.isfinite(x[w]))
        j = np.searchsorted(obs, g.t)
        a, b = x[w, obs[j - 1]], x[w, obs[j]]
        p.loc[g.index, "outside"] = (g.truth < np.minimum(a, b)) | (
            g.truth > np.maximum(a, b)
        )


def tuned_prior():
    pipe = prev.BaseChronosPipeline.from_pretrained(
        str(old.ROOT / "models/chronos-bolt-small"),
        device_map="cuda",
        torch_dtype=torch.float32,
    )
    for mod in list(pipe.model.modules()):
        if all(
            isinstance(getattr(mod, k, None), torch.nn.Linear)
            for k in ("q", "v", "k", "o")
        ):
            for k in ("q", "v"):
                setattr(mod, k, prev.tune.LowRank(getattr(mod, k)))
    params = torch.load(ARCH / "tycho_lora.pt", map_location="cuda", weights_only=True)
    assert set(params) == {
        n for n, _ in pipe.model.named_parameters() if ".up." in n or ".down." in n
    }
    pipe.model.load_state_dict(params, strict=False)
    pipe.model.eval()
    return pipe


def main(dest, stage):
    model = prev.BaseChronosPipeline.from_pretrained(
        str(old.ROOT / "models/chronos-bolt-small"),
        device_map="cuda",
        torch_dtype=torch.float32,
    )
    if stage == "develop":
        dest.mkdir(exist_ok=False, parents=True)
        p = pd.read_csv(PREVIOUS / "tycho_archive.csv.gz")
        x = np.load(ARCH / "tycho_inputs.npz")["inputs"]
        train = p.query("split=='train'")
        rho, n = train_kernel(model, x, train)
        p = p.query("split=='validation'").copy()
        ks = {
            f"s{int(v*100)}": ((1 - v) * toeplitz(rho) + v * np.eye(WIDTH), False)
            for v in SHRINK
        }
        ks["diagonal"] = (np.eye(WIDTH), False)
        h = np.arange(1, WIDTH + 1)
        brown = np.sqrt(np.minimum.outer(h, h) / np.maximum.outer(h, h))
        ks["brownian"] = (brown, False)
        add(p, x, model, ks)
        q = p[p.gap >= 8]
        scores = {
            str(v): float(
                (q[f"s{int(v*100)}"] - q.truth).abs().groupby(q.series).mean().mean()
            )
            for v in SHRINK
        }
        v = float(min(scores, key=scores.get))
        K = ks[f"s{int(v*100)}"][0]
        p["process"] = p[f"s{int(v*100)}"]
        add(p, x, model, dict(nearest=(K, True), diagonal=ks["diagonal"]))
        p.to_csv(dest / "validation.csv.gz", index=False)
        (dest / "model.json").write_text(
            json.dumps(
                dict(
                    rho=rho.tolist(),
                    shrink=v,
                    validation=scores,
                    train_paths=n,
                    train_series=sorted(train.series.unique()),
                ),
                indent=2,
            )
        )
    elif stage == "combine":
        spec = json.loads((dest / "model.json").read_text())
        p = pd.read_csv(dest / "validation.csv.gz")
        x = np.load(ARCH / "tycho_inputs.npz")["inputs"]
        v = spec["shrink"]
        K = (1 - v) * toeplitz(spec["rho"]) + v * np.eye(WIDTH)
        add(p, x, model, dict(combined=(K, False)), tuned_prior())
        q = p.query("gap>=8")
        scores = {
            m: (q[m] - q.truth).abs().groupby(q.series).mean().mean()
            for m in ["process", "combined"]
        }
        (dest / "choice.json").write_text(
            json.dumps(
                dict(scores=scores, chosen=min(scores, key=scores.get)), indent=2
            )
        )
        p[["window", "t", "combined"]].to_csv(
            dest / "validation_combined.csv.gz", index=False
        )
    else:
        assert (dest / "choice.json").exists()
        assert not (dest / "final.csv.gz").exists()
        spec = json.loads((dest / "model.json").read_text())
        x, p, audit, digest = external()
        audit.to_csv(dest / "audit.csv", index=False)
        (dest / "snapshot.sha256").write_text(digest + "\n")
        p = p.merge(
            prev.features(x, p[["window", "t"]], model),
            on=["window", "t"],
            validate="one_to_one",
        )
        p["lora"] = prev.lora("tycho", x, p, "cuda")
        p["hybrid"] = np.where(p.gap > 0, p.lora, p.bidirectional)
        coef = json.loads((PREVIOUS / "tycho_fit.json").read_text())["coefs"][
            "adaptive"
        ]
        p["adaptive"] = (p.raw + prev.matrix(p, True) @ coef).clip(lower=0)
        v = spec["shrink"]
        K = (1 - v) * toeplitz(spec["rho"]) + v * np.eye(WIDTH)
        h = np.arange(1, WIDTH + 1)
        add(
            p,
            x,
            model,
            dict(
                process=(K, False),
                nearest=(K, True),
                diagonal=(np.eye(WIDTH), False),
                brownian=(
                    np.sqrt(np.minimum.outer(h, h) / np.maximum.outer(h, h)),
                    False,
                ),
            ),
        )
        add(p, x, model, dict(combined=(K, False)), tuned_prior())
        np.savez_compressed(dest / "inputs.npz", inputs=x)
        p.to_csv(dest / "final.csv.gz", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["develop", "combine", "final"])
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    main(args.dest, args.stage)
