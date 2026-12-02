"""Show paired external series differences, with independent unit scales."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

folder = Path(sys.argv[1])
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
for ds, ax in zip(["tycho", "cdc"], axes):
    p = pd.read_csv(folder / f"{ds}_external.csv.gz").query(
        "gap>0 and split.str.endswith('additional')"
    )
    for j, (name, g) in enumerate(p.groupby("split")):
        d = (
            ((g.adaptive - g.truth).abs() - (g.corrected - g.truth).abs())
            .groupby(g.series)
            .mean()
        )
        ax.scatter(
            d,
            j + np.random.default_rng(37).uniform(-0.09, 0.09, len(d)),
            alpha=0.6,
            s=22,
            color="#447294",
        )
        ax.scatter(d.mean(), j, marker="D", color="#a13924", zorder=5, s=38)
    ax.axvline(0, color="#444", lw=1)
    ax.set_ylim(-0.45, 1.45)
    ax.set_yticks(
        [0, 1], ["1962–63", "1964–65"] if ds == "tycho" else ["2024", "2025–26"]
    )
    ax.set_title(
        "Tycho · additional states" if ds == "tycho" else "CDC · additional streams"
    )
    ax.set_xlabel(
        "MAE difference (cases)"
        if ds == "tycho"
        else "MAE difference (log concentration)"
    )
fig.suptitle(
    "Internal gaps: adaptive minus endpoint correction\nOne dot per series; diamond is the equal-series mean",
    fontsize=11,
)
fig.savefig(folder / "external_paired.png", dpi=180)
