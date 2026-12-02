from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


def main():
    base = Path(__file__).resolve().parent
    p = pd.concat(
        [pd.read_csv(base / f / "scores.csv") for f in ("development", "evaluation")]
    )
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained")
    for (period, g), ax in zip(p[p.gap == "all"].groupby("period"), axes):
        for name, label in [
            ("chronos", "Frozen Chronos"),
            ("fourier", "Seasonal local level"),
            ("linear", "Linear interpolation"),
        ]:
            q = g[g.method == name]
            ax.plot(q.length, q.mae, marker="o", ms=4, label=label)
        ax.set_title(f"{period}–{str(period+1)[-2:]}")
        ax.set_xticks([26, 52, 104, 156])
        ax.set_xlabel("Left context (weeks)")
        ax.set_ylabel("MAE (reported cases)")
    axes[0].legend(fontsize=8)
    fig.savefig(base / "context_mae.png", dpi=180)


if __name__ == "__main__":
    main()
