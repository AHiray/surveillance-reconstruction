"""Build the shared quantitative exhibits for the paper and presentation."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
OUT = EXP.parent / "paper/final_study"
OUT.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "font.size": 10,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def latex_rows(metric, methods, panels, fmt):
    return (
        "\n".join(
            label
            + " & "
            + " & ".join(format(metric.loc[(method, s)], fmt) for s in panels)
            + r" \\"
            for method, label in methods
        )
        + "\n"
    )


def main():
    d = pd.read_csv(
        EXP / "residual_process/panel/metrics.csv", dtype={"split": str}
    ).query("subset=='long'")
    lookup = d.set_index(["method", "split"]).mae
    methods = [
        ("linear", "Linear interpolation"),
        ("kalman", "Local-level Kalman smoother"),
        ("bidirectional", "Bidirectional Chronos"),
        ("corrected", "With endpoint correction"),
        ("adaptive", "Adaptive multi-observation correction"),
        ("process", r"\textbf{Joint residual estimation}"),
        ("lora", "LoRA with endpoint correction"),
    ]
    (OUT / "tycho_rows.tex").write_text(
        latex_rows(lookup, methods, ["validation", "1966", "1968"], ".2f")
    )
    c = pd.read_csv(HERE / "application/scores.csv").set_index(["method", "period"]).mae
    methods = [
        ("persistence", "Persistence"),
        ("raw", "Raw, missing values retained"),
        ("linear", "Linear, constant edges"),
        ("chord_same_edges", "Linear, shared model edges"),
        ("bidirectional", "Bidirectional, shared model edges"),
        ("joint", r"\textbf{Joint, shared model edges}"),
    ]
    (OUT / "cdc_rows.tex").write_text(
        latex_rows(c, methods, ["2024", "2025+", "all"], ".4f")
    )
    data = pd.read_csv(EXP / "dynamic_information/panel/mse_components.csv")
    g = data[(data.disease == "MEASLES") & data.period.isin(["1970", "1972"])]
    fig, ax = plt.subplots(figsize=(7.0, 2.0), layout="constrained")
    colors = ["#216878", "#c78141", "#726792"]
    for i, row in enumerate(g.itertuples()):
        offset = 0
        for key, color in zip(["level", "slope", "curvature"], colors):
            val = getattr(row, key)
            ax.barh(
                i,
                val,
                left=offset,
                height=0.44,
                color=color,
                label=key.title() if i == 0 else None,
            )
            offset += val
    ax.axvline(0, color="#2e3d45", lw=0.9)
    ax.set_yticks([0, 1], ["1970–71", "1972–73"])
    ax.invert_yaxis()
    ax.set_xlabel("Kalman MSE minus joint-estimator MSE (weekly cases²)")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.34), frameon=False)
    fig.savefig(OUT / "shape.pdf")
    plt.close(fig)
    p = pd.read_csv(EXP / "residual_process/panel/validation.csv.gz")
    eligible = p.query(
        "gap>=8 and condition=='internal_block' and rate==.5 and seed==37"
    ).sort_values(["series", "start", "window", "t"])
    key = eligible.iloc[0]
    g = p[(p.window == key.window) & (p.gap == key.gap)].sort_values("t")
    x = np.load(EXP / "reconstruction/results/tycho_inputs.npz")["inputs"][
        int(key.window)
    ]
    t = np.arange(len(x))
    fig, ax = plt.subplots(figsize=(6.7, 2.55), layout="constrained")
    ax.axvspan(g.t.min() - 0.5, g.t.max() + 0.5, color="#e3efef", alpha=0.8)
    ax.scatter(
        t[np.isfinite(x)],
        x[np.isfinite(x)],
        s=18,
        color="#263b41",
        label="Visible report",
    )
    ax.plot(g.t, g.truth, "o--", ms=3, lw=1, color="#805850", label="Hidden report")
    ax.plot(g.t, g.process, lw=2, color="#216878", label="Joint estimate")
    ax.plot(g.t, g.kalman, lw=1.5, color="#c78141", label="Kalman")
    ax.set_title(
        f"{key.series} · 26 weeks beginning {key.start}", loc="left", fontsize=10
    )
    ax.legend(ncol=4, fontsize=8, loc="upper left")
    ax.set_xlabel("Week in observation window")
    ax.set_ylabel("Reported cases")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
    fig.savefig(OUT / "example.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
