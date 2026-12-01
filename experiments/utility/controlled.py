"""Paired contrasts with original signal held fixed; full-signal strata are retrospective."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def interval(x):
    x = np.asarray(x.dropna(), float)
    if not len(x):
        return (np.nan,) * 3
    draws = np.random.default_rng(7182).choice(x, (2000, len(x)), replace=True).mean(1)
    return (x.mean(), *np.quantile(draws, [0.025, 0.975]))


def analyze(df, dest):
    key = ["domain", "role", "stream", "origin"]
    assert df[df.condition != "native"].groupby(key).retained.nunique().eq(1).all()
    w = df.groupby(key + ["condition"]).delta.mean().unstack()
    speed = df.groupby(key).posthoc_full_rate.first()
    # One historical training median per stream; pooled training median for unseen streams.
    train = speed.xs("selector_train", level="role")
    cut = train.groupby("stream").median()
    fast = (
        speed
        > speed.index.get_level_values("stream")
        .map(cut)
        .fillna(train.median())
        .to_numpy()
    )
    estimates = []
    for a, b in [("block", "random"), ("near", "far"), ("fast", "calm")]:
        v = (w[a] - w[b]).rename("difference").to_frame().assign(fast=fast)
        for role, g in v.groupby("role"):
            groups = (
                g.groupby(["stream", "fast"])
                .difference.mean()
                .unstack()
                .reindex(columns=[False, True])
            )
            for label, vals in [
                ("all", g.groupby("stream").difference.mean()),
                ("slow", groups[False]),
                ("rapid", groups[True]),
                ("rapid_minus_slow", groups[True] - groups[False]),
            ]:
                mean, lo, hi = interval(vals)
                estimates.append(
                    dict(
                        role=role,
                        contrast=a + " minus " + b,
                        stratum=label,
                        delta_difference=mean,
                        lo=lo,
                        hi=hi,
                        sites=vals.notna().sum(),
                        origins=(
                            len(g)
                            if label in ("all", "rapid_minus_slow")
                            else int((g.fast == (label == "rapid")).sum())
                        ),
                    )
                )
    pd.DataFrame(estimates).to_csv(dest / "controlled.csv", index=False)
    # Decompose temporal change on common sites with both strata in both periods.
    decom = []
    for cond in ["regular", "random", "block"]:
        v = w[cond].rename("d").to_frame().assign(fast=fast)
        ref = v.xs("selector_train", level="role")
        for role, g in v.groupby("role"):
            if role == "selector_train":
                continue
            means = (
                lambda x: x.groupby(["stream", "fast"])
                .d.mean()
                .unstack()
                .reindex(columns=[False, True])
            )
            m0, m1 = means(ref).align(means(g), join="inner")
            valid = m0.notna().all(axis=1) & m1.notna().all(axis=1)
            m0, m1 = m0[valid], m1[valid]
            p0 = ref.groupby("stream").fast.mean().reindex(m0.index)
            p1 = g.groupby("stream").fast.mean().reindex(m0.index)
            composition = ((p1 - p0) * (m0[True] - m0[False])).mean()
            within = (
                (1 - p1) * (m1[False] - m0[False]) + p1 * (m1[True] - m0[True])
            ).mean()
            decom.append(
                dict(
                    role=role,
                    condition=cond,
                    sites=len(m0),
                    change=composition + within,
                    rate_mix_component=composition,
                    within_rate_component=within,
                )
            )
    pd.DataFrame(decom).to_csv(dest / "time_decomposition.csv", index=False)


def read(folder):
    return pd.concat(
        [pd.read_csv(p, dtype={"mask": str}) for p in sorted(folder.glob("*.csv.gz"))],
        ignore_index=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    analyze(read(a.folder), a.out)
