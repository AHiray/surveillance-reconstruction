"""Matched direct residual heads. At inference all inputs cover the full calendar gap."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from study import model, process, old, PREV, add_process, WIDTH, toy_panel
from oracle import interior


def design(xs, rows, bolt):
    points = []
    for w in rows.window.unique():
        x = xs[w]
        obs = np.flatnonzero(np.isfinite(x))
        for a, b in zip(obs[:-1], obs[1:]):
            if b - a >= 9:
                points.extend((w, t, a, b) for t in range(a + 1, b))
    g = pd.DataFrame(points, columns=["window", "t", "left", "right"])
    g["gap"] = g.right - g.left - 1
    g["bidirectional"] = 0.0  # unused since all queries are internal
    add_process(g, xs, bolt)
    designs = {"dynamic_head": [], "stat_head": []}
    keys = []
    for w, frame in g.groupby("window"):
        x = xs[w]
        o = np.flatnonzero(np.isfinite(x))
        scale = max(1.0, np.mean(x[o]))
        rough = np.mean(np.abs(np.diff(x[o])) / np.diff(o)) / scale
        sm = old.smoother(x)
        spline = PchipInterpolator(o, x[o])
        for a, gap in frame.groupby("left"):
            b = gap.right.iloc[0]
            t = gap.t.to_numpy()
            pos = 2 * (t - a) / (b - a) - 1
            B = np.stack([pos, pos**2 - np.mean(pos**2)], axis=1)
            assert np.max(abs(B.mean(axis=0))) < 1e-10
            for name, path in [
                ("dynamic_head", gap.process.to_numpy()),
                ("stat_head", spline(t)),
            ]:
                theta = np.linalg.lstsq(B, (path - sm[t]) / scale, rcond=None)[0]
                feat = np.array(
                    [1.0, (b - a) / WIDTH, (x[b] - x[a]) / scale, rough, *theta]
                )
                designs[name].extend(
                    (B[:, :, None] * feat[None, None, :]).reshape(-1, 12) * scale
                )
            keys.extend(zip(gap.window, t))
    index = pd.MultiIndex.from_tuples(keys, names=["window", "t"])
    return {name: pd.DataFrame(arr, index=index) for name, arr in designs.items()}


def run(dest):
    train = pd.read_csv(dest / "train_long.csv.gz")
    val = pd.read_csv(PREV / "validation.csv.gz").query("gap>=8")
    ext = pd.read_csv(dest / "final.csv.gz").query("gap>=8")
    synth = pd.read_csv(dest / "synthetic.csv.gz")
    sx, _ = toy_panel()
    orig = np.load(process.ARCH / "tycho_inputs.npz")["inputs"]
    bolt = model()
    params = {}
    for name, df, xs in [
        ("train", train, orig),
        ("validation", val, orig),
        ("final", ext, np.load(dest / "inputs.npz")["inputs"]),
        ("synthetic", synth, sx),
    ]:
        p = interior(df)
        ix = pd.MultiIndex.from_frame(p[["window", "t"]])
        mats = design(xs, p, bolt)
        out = p[["window", "t"]].copy()
        for k, mat in mats.items():
            X = mat.loc[ix].to_numpy()
            if name == "train":
                keys = [p.window, p.left]
                y = p.truth - p.kalman
                y = (y - y.groupby(keys).transform("mean")).to_numpy()
                Xc = (
                    X
                    - pd.DataFrame(X, index=p.index)
                    .groupby(keys)
                    .transform("mean")
                    .to_numpy()
                )
                wt = 1 / p.groupby("series").t.transform("size").to_numpy()
                wt /= wt.sum()
                A = Xc.T @ (wt[:, None] * Xc)
                beta = np.linalg.solve(
                    A + 0.01 * np.trace(A) / 12 * np.eye(12), Xc.T @ (wt * y)
                )
                params[k] = beta.tolist()
            out[k] = p.kalman.to_numpy() + X @ params[k]
        # Count-valued point estimates use the same nonnegative support as the baselines.
        for k in mats:
            out[k] = out[k].clip(lower=0)
        out.to_csv(dest / f"{name}_heads.csv.gz", index=False)
    (dest / "shape_params.json").write_text(json.dumps(params, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
