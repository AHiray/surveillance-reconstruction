from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
df = pd.concat(
    [pd.read_csv(here / d / "scores.csv") for d in ["pilot", "evaluation"]]
).query("subset=='all'")
arms = [
    "no_remote",
    "original",
    "shuffle",
    "reverse",
    "blocks",
    "phase_shuffle",
    "mean",
    "climate",
]
fig, axes = plt.subplots(1, 3, figsize=(10.5, 4), layout="constrained")
for ax, (period, g) in zip(axes, df.groupby("period")):
    for name, color in [("chronos", "#16667d"), ("seasonal", "#bb6938")]:
        m = g[g.model == name].set_index("arm").mae
        ax.plot(
            m[arms] - m["no_remote"],
            range(len(arms)),
            "o-",
            lw=1,
            label=name,
            color=color,
        )
    ax.axvline(0, color="gray", lw=0.8)
    ax.set_yticks(
        range(len(arms)),
        [
            "Recent only",
            "Original",
            "Shuffled",
            "Reversed",
            "Block shuffled",
            "Season-bin shuffled",
            "Mean only",
            "Season-bin means",
        ],
    )
    ax.invert_yaxis()
    ax.set_title(
        {
            1950: "Development · 1950–51",
            1979: "Holdout · 1979–81",
            1982: "Holdout · 1982–84",
        }[period]
    )
    ax.set_xlabel("MAE minus recent only (cases)")
axes[0].legend(fontsize=8)
fig.savefig(here / "context_effects.png", dpi=170)
