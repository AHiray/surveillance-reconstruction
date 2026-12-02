"""Describe the actual remote information and how much each intervention changes."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from context import panel, transform, ARMS, RANDOM, SEEDS


def describe(stage, dest):
    ctx, labels, _ = panel(stage)
    info = labels.drop_duplicates("window").set_index("window")
    rows = []
    for w, (l, r, n, a, s) in enumerate(ctx):
        ix = np.isfinite(l[:78])
        y = l[:78][ix]
        for arm in ARMS:
            if arm == "no_remote":
                continue
            for seed in SEEDS if arm in RANDOM else [0]:
                v = transform(l, a, s, arm, seed)[:78][ix]
                rows.append(
                    dict(
                        period=info.loc[w, "period"],
                        window=w,
                        series=s,
                        arm=arm,
                        seed=seed,
                        remote_count=len(y),
                        recent_count=np.isfinite(l[78:]).sum(),
                        remote_mean=y.mean(),
                        fraction_changed=np.mean(~np.isclose(v, y)),
                    )
                )
    d = pd.DataFrame(rows)
    cols = ["remote_count", "recent_count", "remote_mean", "fraction_changed"]
    d.groupby(["period", "arm", "window"])[cols].mean().groupby(
        ["period", "arm"]
    ).mean().to_csv(dest / "interventions.csv")


if __name__ == "__main__":
    describe(sys.argv[1], Path(sys.argv[2]))
