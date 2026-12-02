"""Paired evaluation; do not count repeated masked points as independent sites."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from run_stage import PREV

sys.path.insert(0, str(PREV))
from score import score

METHODS = "linear pchip kalman bidirectional corrected multi endpoint_fit adaptive lora hybrid".split()


def evaluate(folder):
    metrics, pairs, mech = [], [], []
    for ds in ["tycho", "cdc"]:
        arch = pd.read_csv(folder / f"{ds}_archive.csv.gz")
        cut = arch.query("split=='train' and gap>0").rough.median()
        selected = json.loads((folder / f"{ds}_fit.json").read_text())["selected"]
        for source, df in [
            ("archive", arch),
            ("external", pd.read_csv(folder / f"{ds}_external.csv.gz")),
        ]:
            df = df.merge(
                pd.read_csv(folder / f"{ds}_{source}_messages37.csv.gz"),
                on=["window", "t"],
                validate="one_to_one",
            )
            repeat = pd.read_csv(folder / f"{ds}_{source}_messages89.csv.gz").rename(
                columns={"cross_message": "cross89", "self_message": "self89"}
            )
            df = df.merge(repeat, on=["window", "t"], validate="one_to_one")
            if source == "external":
                df = df.merge(
                    pd.read_csv(folder / f"{ds}_external_moment.csv.gz"),
                    on=["window", "t"],
                    validate="one_to_one",
                )
            if source == "archive":
                df = df.copy()
                df.loc[df.split == "test", "split"] = np.where(
                    df.loc[df.split == "test", "withheld"],
                    "old_test_withheld",
                    "old_test_seen",
                )
            for split, p in df.groupby("split"):
                p = p.sort_values(["window", "t"])
                subsets = {
                    "all": p,
                    "interior": p[p.gap > 0],
                    "edge": p[p.gap == 0],
                    "1-2": p[p.gap.between(1, 2)],
                    "3-7": p[p.gap.between(3, 7)],
                    "8+": p[p.gap >= 8],
                    "outer": p[(p.gap > 0) & ((p.z < 0.25) | (p.z > 0.75))],
                    "middle": p[(p.gap > 0) & p.z.between(0.25, 0.75)],
                    "rougher": p[(p.gap > 0) & (p.rough > cut)],
                    "smoother": p[(p.gap > 0) & (p.rough <= cut)],
                }
                for rate, g in p.groupby("rate"):
                    subsets[f"rate{rate}"] = g
                for sub, g in subsets.items():
                    if g.empty:
                        continue
                    methods = (
                        METHODS
                        + [
                            "self_message",
                            "cross_message",
                            "self89",
                            "cross89",
                            "moment",
                        ]
                        + (["adapter"] if source == "archive" else [])
                    )
                    if sub == "all":
                        metrics.append(
                            score(g, methods).assign(
                                dataset=ds, split=split, subset=sub
                            )
                        )
                    else:
                        errors = g[methods].subtract(g.truth, axis=0)
                        a = errors.abs().groupby(g.series).mean()
                        r = errors.pow(2).groupby(g.series).mean().pow(0.5)
                        metrics.append(
                            pd.DataFrame(
                                dict(
                                    method=methods,
                                    mae=a.mean(),
                                    rmse=r.mean(),
                                    series=len(a),
                                    points=len(g),
                                    dataset=ds,
                                    split=split,
                                    subset=sub,
                                )
                            )
                        )
                    for a, b in [
                        ("cross_message", "self_message"),
                        ("cross89", "self89"),
                        ("cross_message", "hybrid"),
                        ("adaptive", "kalman"),
                        ("adaptive", "linear"),
                        ("multi", "corrected"),
                        ("adaptive", "endpoint_fit"),
                        (selected, "corrected"),
                        ("corrected", "linear"),
                        ("corrected", "bidirectional"),
                        ("hybrid", "lora"),
                        ("hybrid", "kalman"),
                        ("hybrid", "corrected"),
                    ]:
                        delta = (
                            ((g[a] - g.truth).abs() - (g[b] - g.truth).abs())
                            .groupby(g.series)
                            .mean()
                        )
                        ci = np.quantile(
                            np.random.default_rng(37)
                            .choice(delta, (4000, len(delta)))
                            .mean(axis=1),
                            [0.025, 0.975],
                        )
                        pairs.append(
                            dict(
                                dataset=ds,
                                split=split,
                                subset=sub,
                                a=a,
                                b=b,
                                delta=delta.mean(),
                                low=ci[0],
                                high=ci[1],
                                sites=len(delta),
                                wins=(delta < 0).sum(),
                                losses=(delta > 0).sum(),
                            )
                        )
                    if sub in [
                        "interior",
                        "1-2",
                        "3-7",
                        "8+",
                        "outer",
                        "middle",
                        "rougher",
                        "smoother",
                    ]:
                        for tag, u, v in [
                            ("forward", g.opposite_F, g.truth - g.F),
                            ("reverse", g.opposite_R, g.truth - g.R),
                            ("endpoint", g.endpoint, g.truth - g.raw),
                            (
                                "innovation_after_endpoint",
                                g.innovation,
                                g.truth - g.raw - g.endpoint,
                            ),
                            (
                                "curvature_vs_chord",
                                g.corrected - g.linear,
                                g.truth - g.linear,
                            ),
                        ]:
                            z = pd.DataFrame(dict(u=u, v=v, series=g.series))
                            cors = []
                            for _, s in z.groupby("series"):
                                if (
                                    len(s) >= 5
                                    and s.u.nunique() > 1
                                    and s.v.nunique() > 1
                                ):
                                    cors.append(s.u.rank().corr(s.v.rank()))
                            mech.append(
                                dict(
                                    dataset=ds,
                                    split=split,
                                    subset=sub,
                                    signal=tag,
                                    mean_site_spearman=(
                                        np.mean(cors) if cors else np.nan
                                    ),
                                    sites=len(cors),
                                    points=len(g),
                                    extra_available=(g.extras > 0).mean(),
                                )
                            )
    pd.concat(metrics, ignore_index=True).to_csv(folder / "metrics.csv", index=False)
    pd.DataFrame(pairs).drop_duplicates().to_csv(folder / "paired.csv", index=False)
    pd.DataFrame(mech).to_csv(folder / "mechanism.csv", index=False)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
