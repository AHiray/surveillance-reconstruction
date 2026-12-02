"""Exact post-hoc MSE decomposition of longitudinal errors in each scored gap."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from oracle import interior, PREV


def analyze(df):
    q = interior(df).query("gap>=8").copy()
    keys = [q.window, q.left]
    t = q.t - q.t.groupby(keys).transform("mean")
    den = t.pow(2).groupby(keys).transform("sum")
    comps = {}
    for m in ["kalman", "process"]:
        r = q[m] - q.truth
        level = r.groupby(keys).transform("mean")
        slope = t * (r * t).groupby(keys).transform("sum") / den.replace(0, 1)
        comps[m] = dict(total=r, level=level, slope=slope, curvature=r - level - slope)
    out = {}
    for k in comps["kalman"]:
        delta = comps["kalman"][k] ** 2 - comps["process"][k] ** 2
        out[k] = delta.groupby(q.series).mean().mean()
    np.testing.assert_allclose(
        out["total"], sum(out[k] for k in ["level", "slope", "curvature"]), atol=1e-9
    )
    out["gaps_with_curvature_support"] = (
        q.groupby(["window", "left"]).size() >= 3
    ).sum()
    return out


def run(dest):
    frames = []
    for fname in ["validation", "final"]:
        p = pd.read_csv(PREV / f"{fname}.csv.gz")
        frames.extend(("MEASLES", str(s), g) for s, g in p.groupby("split"))
    p = pd.read_csv(dest / "final.csv.gz")
    frames.extend((d, str(s), g) for (d, s), g in p.groupby(["disease", "split"]))
    syn = pd.read_csv(dest / "synthetic.csv.gz")
    frames.extend(("synthetic", m, syn.assign(truth=syn[m])) for m in ["wave", "pulse"])
    pd.DataFrame(
        [dict(disease=d, period=s, **analyze(g)) for d, s, g in frames]
    ).to_csv(dest / "mse_components.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
