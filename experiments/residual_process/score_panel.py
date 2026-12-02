"""Paired site-macro scores, subgroup support and shape diagnostics."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from experiment import PREVIOUS, WIDTH
from score import score

METHODS = "linear pchip kalman bidirectional corrected adaptive lora hybrid diagonal brownian nearest process combined".split()


def main(dest):
    val = pd.read_csv(dest / "validation.csv.gz").merge(
        pd.read_csv(dest / "validation_combined.csv.gz"),
        on=["window", "t"],
        validate="one_to_one",
    )
    ext = pd.read_csv(dest / "final.csv.gz", dtype={"split": str})
    metrics, pairs, shape, site_rows, coverage = [], [], [], [], []
    x = np.load(dest / "inputs.npz")["inputs"]
    ext["n_exact"] = np.isfinite(x).sum(axis=1)[ext.window] + ext.groupby(
        "window"
    ).t.transform("size")
    for split, g in [("validation", val), *ext.groupby("split")]:
        p = g.sort_values(["window", "t"]).copy()
        subsets = {
            "all": p,
            "internal": p[p.gap > 0],
            "edge": p[p.gap == 0],
            "length1-2": p[p.gap.between(1, 2)],
            "length3-7": p[p.gap.between(3, 7)],
            "long": p[p.gap >= 8],
            "outside": p[p.outside],
            "long_outside": p[(p.gap >= 8) & p.outside],
        }
        tiles = p.drop_duplicates(["series", "start"])
        labels = p.drop_duplicates(["series", "start", "t"])
        coverage.append(
            dict(
                split=split,
                tiles=len(tiles),
                sites=p.series.nunique(),
                median_original_reports=tiles.n_exact.median(),
                median_scored_count=labels.truth.median(),
                n_dates=len(labels),
                points=len(p),
            )
        )
        subsets["dense_long_posthoc"] = p[(p.gap >= 8) & (p.n_exact >= 21)]
        subsets.update(
            {f"{c}_{r}": g for (c, r), g in p.groupby(["condition", "rate"])}
        )
        for key, q in subsets.items():
            if len(q) == 0:
                continue
            err = q[METHODS].sub(q.truth, axis=0)
            mae = err.abs().groupby(q.series).mean()
            rmse = err.pow(2).groupby(q.series).mean().pow(0.5)
            if key in ("all", "long"):
                tab = score(q, METHODS)
            else:
                tab = pd.DataFrame(
                    dict(
                        method=METHODS,
                        mae=mae.mean().values,
                        rmse=rmse.mean().values,
                        series=len(mae),
                        points=len(q),
                        windows=q.window.nunique(),
                    )
                )
            metrics.append(tab.assign(split=split, subset=key))
            for a, b in [
                ("process", "kalman"),
                ("combined", "kalman"),
                ("process", "nearest"),
                ("process", "brownian"),
                ("process", "adaptive"),
                ("process", "lora"),
                ("combined", "lora"),
                ("combined", "adaptive"),
                ("combined", "process"),
                ("process", "linear"),
            ]:
                diff = mae[a] - mae[b]
                rng = np.random.default_rng(37)
                ci = np.quantile(
                    rng.choice(diff, (4000, len(diff))).mean(axis=1), [0.025, 0.975]
                )
                pairs.append(
                    dict(
                        split=split,
                        subset=key,
                        a=a,
                        b=b,
                        delta=diff.mean(),
                        low=ci[0],
                        high=ci[1],
                        sites=len(diff),
                        wins=(diff < 0).sum(),
                        losses=(diff > 0).sum(),
                    )
                )
            if key == "long":
                site_rows.append(mae.reset_index().assign(split=split))
                # Correlation of departures from the chord, excluding constant rank vectors.
                for m in METHODS:
                    cors = []
                    for _, site in q.groupby("series"):
                        u, v = site[m] - site.linear, site.truth - site.linear
                        if u.nunique() > 1 and v.nunique() > 1:
                            cors.append(u.rank().corr(v.rank()))
                    shape.append(
                        dict(
                            split=split,
                            method=m,
                            mean_site_spearman=np.mean(cors) if cors else np.nan,
                            sites=len(cors),
                        )
                    )
    pd.concat(metrics, ignore_index=True).to_csv(dest / "metrics.csv", index=False)
    pd.DataFrame(pairs).to_csv(dest / "pairs.csv", index=False)
    pd.DataFrame(coverage).to_csv(dest / "coverage.csv", index=False)
    pd.DataFrame(shape).to_csv(dest / "shape.csv", index=False)
    sites = pd.concat(site_rows, ignore_index=True)
    sites.to_csv(dest / "long_sites.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 3.3), layout="constrained")
    for i, (title, g) in enumerate(sites[sites.split != "validation"].groupby("split")):
        for j, m in enumerate(["process", "combined"]):
            delta = g[m] - g.lora
            y = i + 0.22 * j
            ax.scatter(
                delta,
                y + np.random.default_rng(37).uniform(-0.04, 0.04, len(g)),
                s=18,
                label=m if i == 0 else None,
                color=["#26749a", "#ba6533"][j],
            )
            ax.scatter(delta.mean(), y, marker="D", color="black", s=26)
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_yticks([0.11, 1.11], ["1966–67", "1968–69"])
    ax.set_xlabel("Long-gap MAE difference versus LoRA (cases); diamond = state mean")
    ax.legend()
    fig.savefig(dest / "long_gaps.png", dpi=160)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
