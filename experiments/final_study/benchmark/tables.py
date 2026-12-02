"""Produce matched paper and slide tables directly from archived point scores."""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "paper/final_study"
SCORES = pd.read_csv(HERE / "results/scores.csv").set_index(
    ["method", "period", "subset"]
)
MAIN = {
    "mean": "Mean imputation",
    "linear": "Linear interpolation",
    "pchip": "PCHIP interpolation",
    "kalman": "Kalman smoother",
    "gp": "Gaussian process regression",
    "moment": "MOMENT",
    "process": "Ours (joint estimation)",
}
ABLATION = {
    "forward": "Unidirectional Chronos",
    "bidirectional": "Bidirectional Chronos",
    "corrected": "Endpoint correction",
    "process": "Joint residual estimation",
}
COLUMNS = [(p, s) for p in [1966, 1968] for s in ["all", "long"]]


def table(name, methods):
    rows = []
    for m, label in methods.items():
        cells = []
        for period, subset in COLUMNS:
            pair = []
            for metric in ["mae", "rmse"]:
                v = SCORES.at[(m, period, subset), metric]
                best = min(
                    SCORES.at[(other, period, subset), metric] for other in methods
                )
                value = f"{v:.2f}"
                pair.append(r"\textbf{" + value + "}" if v == best else value)
            cells.append(" / ".join(pair))
        rows.append(" & ".join([label] + cells) + r" \\")
    (OUT / name).write_text("\n".join(rows) + "\n")


def main():
    table("tycho_rows.tex", MAIN)
    table("ablation_rows.tex", ABLATION)
    fig, axes = plt.subplots(
        1, 2, figsize=(7.1, 2.7), sharey=True, layout="constrained"
    )
    for ax, p in zip(axes, [1966, 1968]):
        for i, (method, label) in enumerate(MAIN.items()):
            v = [
                SCORES.at[(method, p, s), "mae"] - SCORES.at[("kalman", p, s), "mae"]
                for s in ["all", "long"]
            ]
            ax.plot(v, [i, i], color=".77", lw=1)
            for j, (d, marker, color) in enumerate(
                zip(v, ["o", "D"], ["#216878", "#b76d25"])
            ):
                ax.plot(
                    d,
                    i,
                    marker,
                    color=color,
                    ms=4,
                    label=["All gaps", "Long internal"][j] if i == 0 else None,
                )
        ax.axvline(0, color=".35", lw=0.7, ls=":")
        ax.set_title(f"{p}–{str(p+1)[-2:]}")
        ax.set_yticks(range(len(MAIN)), MAIN.values(), fontsize=8)
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=8, frameon=False)
    fig.supxlabel("MAE difference from Kalman (weekly cases)", fontsize=9)
    fig.savefig(OUT / "benchmark.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
