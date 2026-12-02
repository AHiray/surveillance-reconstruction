"""Compute site-paired differences in expected loss on shared, scored reports."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from context import errors


def main(dest):
    p = pd.read_csv(dest / "points.csv.gz")
    scores = []
    pairs = []
    seeds = []
    sites = []
    for period, g in p.groupby("period"):
        unique = g[g.arm == "original"]
        common = unique.groupby(["series", "start"]).gap.nunique()
        keys = common[common == 2].index
        matched = g[
            pd.MultiIndex.from_frame(g[["series", "start"]]).isin(keys) & (g.h < 8)
        ]
        subsets = [
            ("all", g),
            *[(f"month{m}", v) for m, v in g.groupby("month")],
            *[(f"gap{n}", v) for n, v in g.groupby("gap")],
            *[(f"matched{n}", v) for n, v in matched.groupby("gap")],
        ]
        for sub, q in subsets:
            store = {}
            for (arm, seed), z in q.groupby(["arm", "seed"]):
                for m in ["chronos", "seasonal"]:
                    e = errors(z, m)
                    store.setdefault((m, arm), []).append(e)
                    if sub == "all":
                        seeds.append(
                            dict(
                                period=period,
                                model=m,
                                arm=arm,
                                seed=seed,
                                **e.mean().to_dict(),
                            )
                        )
            store = {k: sum(v) / len(v) for k, v in store.items()}
            origin = q[q.arm == "original"]
            for (model, arm), s in store.items():
                scores.append(
                    dict(
                        period=period,
                        subset=sub,
                        model=model,
                        arm=arm,
                        states=len(s),
                        windows=origin.window.nunique(),
                        points=len(origin),
                        **s.mean().to_dict(),
                    )
                )
                if sub == "all":
                    sites.append(
                        s.reset_index().assign(period=period, model=model, arm=arm)
                    )
            contrasts = [
                ((m, a), (m, b))
                for m in ("chronos", "seasonal")
                for a, b in [
                    ("original", "no_remote"),
                    ("mean", "no_remote"),
                    ("original", "mean"),
                    ("original", "reverse"),
                    ("original", "shuffle"),
                    ("original", "phase_shuffle"),
                    ("original", "blocks"),
                    ("shuffle", "mean"),
                    ("phase_shuffle", "shuffle"),
                    ("climate", "mean"),
                ]
            ]
            contrasts.extend(
                [(("chronos", a), ("seasonal", a)) for a in q.arm.unique()]
            )
            for a, b in contrasts:
                delta = store[a] - store[b]
                ci = np.quantile(
                    np.random.default_rng(37)
                    .choice(delta.mae, (4000, len(delta)))
                    .mean(axis=1),
                    [0.025, 0.975],
                )
                pairs.append(
                    dict(
                        period=period,
                        subset=sub,
                        first="/".join(a),
                        second="/".join(b),
                        low=ci[0],
                        high=ci[1],
                        states=len(delta),
                        wins=(delta.mae < 0).sum(),
                        **delta.mean().to_dict(),
                    )
                )
    for name, records in [("scores", scores), ("pairs", pairs), ("seeds", seeds)]:
        pd.DataFrame(records).to_csv(dest / f"{name}.csv", index=False)
    pd.concat(sites, ignore_index=True).to_csv(dest / "sites.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
