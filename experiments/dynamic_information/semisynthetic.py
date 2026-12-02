"""Supplemental simulation with real count templates and controlled observations."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from study import model, predictions, WIDTH, old
from evaluate import BASE, peak_metrics
from decompose import analyze
from oracle import interior


def run(dest, dense=False):
    prefix = "dense_semisynthetic" if dense else "semisynthetic"
    p = pd.read_csv(dest / "final.csv.gz")
    x = np.load(dest / "inputs.npz")["inputs"]
    params = json.loads((dest / "fit.json").read_text())
    xs, rows = [], []
    for (d, site, start), g in p.groupby(["disease", "series", "start"]):
        raw = x[g.window.iloc[0]].copy()
        raw[g.t] = g.truth
        observed = np.isfinite(raw)
        h = np.arange(8, 18)
        if (
            observed.sum() < (21 if dense else WIDTH)
            or observed[h].sum() < 6
            or not (observed[:8].any() and observed[18:].any())
        ):
            continue
        for seed in [37, 89]:
            rng = np.random.default_rng(old.stable(f"{site}/{d}/{start}/{seed}"))
            y = np.full(WIDTH, np.nan)
            y[observed] = rng.poisson(raw[observed])
            h = np.arange(8, 18)
            y[h] = np.nan
            w = len(xs)
            xs.append(y)
            amp = np.mean(raw[np.isfinite(y)])
            pulse = amp * np.sin(np.pi * (np.arange(10) + 1) / 11) ** 2
            rows.extend(
                (w, t, d, site, start, seed, raw[t], raw[t] + pulse[k])
                for k, t in enumerate(h)
                if observed[t]
            )
    q = pd.DataFrame(
        rows, columns="window t disease series start seed template pulse".split()
    )
    q = predictions(q, np.array(xs), model(), params)
    q.to_csv(dest / f"{prefix}.csv.gz", index=False)
    rows, components = [], []
    for d, g in q.groupby("disease"):
        for target in ["template", "pulse"]:
            z = interior(g.assign(truth=g[target]))
            components.append(dict(disease=d, target=target, **analyze(z)))
            for m in BASE:
                error = z[m] - z.truth
                rows.append(
                    dict(
                        disease=d,
                        target=target,
                        method=m,
                        mae=error.abs().groupby(z.series).mean().mean(),
                        rmse=error.pow(2).groupby(z.series).mean().pow(0.5).mean(),
                        tiles=z[["series", "start"]].drop_duplicates().shape[0],
                        windows=z.window.nunique(),
                        sites=z.series.nunique(),
                        **peak_metrics(z, m),
                    )
                )
    pd.DataFrame(rows).to_csv(dest / f"{prefix}_metrics.csv", index=False)
    pd.DataFrame(components).to_csv(dest / f"{prefix}_components.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--dense" in sys.argv[2:])
