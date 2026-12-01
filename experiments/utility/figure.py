"""Show the gap between attainable and realized predictive accuracy."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def plot():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True, layout="constrained")
    names = {
        "A": "Interpolation + Grid-GRU",
        "B": "Direct time-aware GRU",
        "equal": "Equal ensemble",
        "history": "Verified historical error",
        "missing": "Missingness only",
        "signal": "Signal only",
        "adaptive": "Combined selector",
        "oracle": "Oracle (uses outcomes)",
    }
    for ax, domain, role, title in zip(
        axes,
        ["tycho", "cdc_matched"],
        ["fresh_test", "past_test"],
        ["Tycho · 1958–59 time holdout", "CDC · 2026 retrospective"],
    ):
        s = pd.read_csv(ROOT / "selection" / domain / "metrics.csv")
        s = s[(s.condition == "primary") & (s.role == role)].copy()
        s["percent"] = 100 * s.gain / s.best_fixed
        for i, m in enumerate(names):
            x = s[s.method == m].percent.to_numpy()
            ax.plot([min(x), max(x)], [i, i], color="#777777")
            ax.scatter(x, i + np.array([-0.09, 0, 0.09]), s=17, color="#437795")
            ax.plot(x.mean(), i, "D", ms=5, color="#153747")
        ax.axvline(0, ls="--", lw=1, color="black")
        ax.set_title(title)
        ax.set_xlim(-15, 18)
        ax.set_xlabel("MAE improvement over best fixed route (%)")
    axes[0].set_yticks(range(len(names)), names.values())
    axes[0].invert_yaxis()
    fig.savefig(ROOT / "gain.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot()
