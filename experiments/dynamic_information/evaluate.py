"""Metrics use identical hidden reports, gap-level decisions and site-level resampling."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from oracle import diagnose, interior, PREV
from study import augment

BASE = "kalman linear bidirectional adaptive process equal chronos_probe stat_probe".split()
HEADS = ["dynamic_head", "stat_head"]


def peak_metrics(p, method):
    g = p.groupby(["window", "left"])
    series = g.series.first()
    ti = p.loc[g.truth.idxmax()].set_index(["window", "left"]).t
    pi = p.loc[g[method].idxmax()].set_index(["window", "left"]).t
    nonflat = g.truth.nunique() > 1
    dy = g.truth.diff()
    dp = g[method].diff()
    valid = dy.notna() & dy.ne(0)
    return dict(
        peak_mag=(g.truth.max() - g[method].max()).abs().groupby(series).mean().mean(),
        peak_time=(ti - pi).abs()[nonflat].groupby(series).mean().mean(),
        n_peaks=int(nonflat.sum()),
        trend=np.sign(dy[valid]).eq(np.sign(dp[valid])).groupby(p.series).mean().mean(),
        n_changes=int(valid.sum()),
    )


def evaluate(dest):
    fit = json.loads((dest / "fit.json").read_text())
    ext = pd.read_csv(dest / "final.csv.gz")
    sx = pd.read_csv(dest / "synthetic.csv.gz").merge(
        pd.read_csv(dest / "synthetic_heads.csv.gz"),
        validate="one_to_one",
        on=["window", "t"],
    )
    ext = ext.merge(
        pd.read_csv(dest / "final_heads.csv.gz"),
        on=["window", "t"],
        how="left",
        validate="one_to_one",
    )
    val = augment(pd.read_csv(PREV / "validation.csv.gz"), fit).merge(
        pd.read_csv(dest / "validation_heads.csv.gz"),
        on=["window", "t"],
        how="left",
        validate="one_to_one",
    )
    oracle, metrics, pairs, uncertainty, gap_rows = [], [], [], [], []
    panels = [
        ("MEASLES", "old_validation", val),
        *[(d, str(s), p) for (d, s), p in ext.groupby(["disease", "split"])],
    ]
    for d, s, frame in panels:
        p = interior(frame)
        for subset, q in [
            ("long", p[p.gap >= 8]),
            ("all_internal", p),
            ("short", p[p.gap < 8]),
        ]:
            q = q.copy()
            group = [q.window, q.left]
            methods = BASE + (HEADS if subset == "long" else [])
            assert np.isfinite(q[methods].values).all()
            info = dict(disease=d, period=s, subset=subset)
            oracle.append(dict(**info, **diagnose(q)))
            # One oracle decision for every scored part of a gap.
            e = (
                q[["kalman", "process"]]
                .sub(q.truth, axis=0)
                .abs()
                .groupby(group)
                .transform("mean")
            )
            q["oracle"] = np.where(e.process < e.kalman, q.process, q.kalman)
            for m in methods + ["oracle"]:
                r = q[m] - q.truth
                c = r - r.groupby(group).transform("mean")
                score = dict(
                    method=m,
                    mae=r.abs().groupby(q.series).mean().mean(),
                    rmse=r.pow(2).groupby(q.series).mean().pow(0.5).mean(),
                    centered_mae=c.abs().groupby(q.series).mean().mean(),
                    points=len(q),
                    sites=q.series.nunique(),
                )
                if subset == "long":
                    score.update(peak_metrics(q, m))
                metrics.append(dict(**info, **score))
            for a, b in [
                ("process", "kalman"),
                ("equal", "kalman"),
                ("chronos_probe", "stat_probe"),
            ] + (
                [("dynamic_head", "stat_head"), ("dynamic_head", "kalman")]
                if subset == "long"
                else []
            ):
                diff = (
                    ((q[a] - q.truth).abs() - (q[b] - q.truth).abs())
                    .groupby(q.series)
                    .mean()
                )
                ci = np.quantile(
                    np.random.default_rng(37)
                    .choice(diff, (4000, len(diff)))
                    .mean(axis=1),
                    [0.025, 0.975],
                )
                pairs.append(
                    dict(
                        **info,
                        a=a,
                        b=b,
                        delta=diff.mean(),
                        low=ci[0],
                        high=ci[1],
                        wins=(diff < 0).sum(),
                        sites=len(diff),
                    )
                )
            if subset == "long":
                q["disagreement"] = (q.F - q.R).abs() / (1 + q.kalman)
                q["benefit"] = (q.kalman - q.truth).abs() - (q.process - q.truth).abs()
                q["ae_k"] = (q.kalman - q.truth).abs()
                q["ae_c"] = (q.process - q.truth).abs()
                agg = {
                    "series": "first",
                    "start": "first",
                    "t": "size",
                    "gap": "first",
                    "ae_k": "mean",
                    "ae_c": "mean",
                    "benefit": "mean",
                    "disagreement": "mean",
                }
                if "relative_spread" in q:
                    agg["relative_spread"] = "mean"
                gg = q.groupby(["window", "left"]).agg(agg)
                gap_rows.append(gg.reset_index().assign(disease=d, period=s))
                for feature in ["disagreement", "relative_spread"]:
                    if feature not in gg:
                        continue
                    cor = [
                        g[feature].rank().corr(g.benefit.rank())
                        for _, g in gg.groupby("series")
                        if len(g) >= 5
                        and min(g[feature].nunique(), g.benefit.nunique()) > 1
                    ]
                    uncertainty.append(
                        dict(
                            **info,
                            feature=feature,
                            mean_site_rank=np.mean(cor) if cor else np.nan,
                            sites=len(cor),
                        )
                    )
    synth = []
    for latent in ["wave", "pulse"]:
        q = interior(sx.assign(truth=sx[latent]))
        for m in BASE + HEADS:
            r = q[m] - q.truth
            synth.append(
                dict(
                    latent=latent,
                    method=m,
                    mae=r.abs().mean(),
                    rmse=np.sqrt((r**2).mean()),
                    **peak_metrics(q, m),
                )
            )
    for name, rows in [
        ("metrics", metrics),
        ("oracle_summary", oracle),
        ("paired", pairs),
        ("uncertainty", uncertainty),
        ("synthetic_metrics", synth),
    ]:
        pd.DataFrame(rows).to_csv(dest / f"{name}.csv", index=False)
    pd.concat(gap_rows, ignore_index=True).to_csv(
        dest / "long_gap_errors.csv.gz", index=False
    )
    o = pd.DataFrame(oracle).query("subset=='long' and period!='old_validation'")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), layout="constrained")
    for ax, (d, g) in zip(axes, o.groupby("disease")):
        g.set_index("period")[["kalman", "process", "oracle"]].plot.bar(
            ax=ax, rot=0, color=["#456b86", "#c87143", "#768766"]
        )
        ax.set_title(d.title())
        ax.set_xticklabels(["1970–71", "1972–73"])
        ax.set_xlabel("")
        ax.set_ylabel("Long-gap MAE (reported cases)")
    fig.savefig(dest / "oracle.png", dpi=170)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
