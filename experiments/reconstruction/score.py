"""Series-balanced metrics and paired series bootstrap for identical hidden reports."""

import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = "linear pchip kalman forward bidirectional corrected moment adapter adapter_no_bolt".split()


def score(p, methods):
    result = []
    y = p.truth
    for name in methods:
        group = p.window
        pred = p[name]
        assert np.isfinite(pred).all()
        error = pred - y
        by_site = (
            p.assign(ae=error.abs(), se=error**2).groupby("series")[["ae", "se"]].mean()
        )
        # Earliest maximizing hidden time; timing undefined for a flat target.
        g = p.groupby("window")
        yt = p.loc[g.truth.idxmax()].set_index("window").t
        pt = p.loc[g[name].idxmax()].set_index("window").t
        nonflat = g.truth.nunique() > 1
        peak_time = (pt - yt).abs()[nonflat]
        peak_mag = (g[name].max() - g.truth.max()).abs()
        series = g.series.first()
        dy = y.groupby(group).diff()
        dp = pred.groupby(group).diff()
        valid = dy.notna() & dy.ne(0)
        trend = np.sign(dp[valid]).eq(np.sign(dy[valid]))
        result.append(
            dict(
                method=name,
                mae=by_site.ae.mean(),
                rmse=np.sqrt(by_site.se).mean(),
                peak_magnitude=peak_mag.groupby(series).mean().mean(),
                peak_timing=peak_time.groupby(series).mean().mean(),
                trend=trend.groupby(p.series).mean().mean(),
                n_trends=int(valid.sum()),
                n_peaks=len(peak_time),
                series=len(by_site),
                tiles=p[["series", "start"]].drop_duplicates().shape[0],
                windows=group.nunique(),
                points=len(p),
            )
        )
    return pd.DataFrame(result)


def paired(p, ds, split, cohort):
    rows = []
    for a, b in [
        ("corrected", "bidirectional"),
        ("corrected", "linear"),
        ("lora", "corrected"),
        ("lora", "linear"),
        ("lora", "kalman"),
        ("adapter", "adapter_no_bolt"),
        ("kalman", "linear"),
    ]:
        d = ((p[a] - p.truth).abs() - (p[b] - p.truth).abs()).groupby(p.series).mean()
        boot = np.random.default_rng(37).choice(d, (4000, len(d))).mean(axis=1)
        rows.append(
            dict(
                dataset=ds,
                split=split,
                cohort=cohort,
                a=a,
                b=b,
                difference=d.mean(),
                lower=np.quantile(boot, 0.025),
                upper=np.quantile(boot, 0.975),
                series=len(d),
            )
        )
    return rows


def main(folder):
    tables, contrasts, gaps = [], [], []
    for ds in ["tycho", "cdc"]:
        full = pd.read_csv(folder / f"{ds}_points.csv.gz")
        full = full.merge(
            pd.read_csv(folder / f"{ds}_lora.csv.gz"),
            on=["window", "t"],
            validate="one_to_one",
        )
        x = np.load(folder / f"{ds}_inputs.npz")["inputs"]
        assert np.isnan(x[full.window, full.t]).all()
        assert full.groupby(["series", "start"]).split.nunique().max() == 1
        tab = pd.read_csv(folder / f"{ds}_tabular_subset.csv.gz")
        for panel, p, methods in [
            ("full", full, BASE + ["lora"]),
            ("tabular_subset", tab, BASE + ["tabpfn"]),
        ]:
            for (split, hold), sub in p[p.split != "train"].groupby(
                ["split", "withheld"]
            ):
                cohort = "withheld" if hold else "seen"
                if panel == "full":
                    contrasts.extend(paired(sub, ds, split, cohort))
                for (cond, rate), frame in [
                    (("all", 0), sub),
                    *sub.groupby(["condition", "rate"]),
                ]:
                    tables.append(
                        score(frame, methods).assign(
                            dataset=ds,
                            panel=panel,
                            split=split,
                            cohort=cohort,
                            condition=cond,
                            rate=rate,
                        )
                    )
        for w, group in full[full.split != "train"].groupby("window"):
            o = np.flatnonzero(np.isfinite(x[w]))
            for row in group.itertuples():
                j = np.searchsorted(o, row.t)
                if j == 0 or j == len(o):
                    kind = "edge"
                else:
                    length = o[j] - o[j - 1] - 1
                    kind = (
                        "interior 1-2"
                        if length <= 2
                        else "interior 3-7" if length <= 7 else "interior 8+"
                    )
                for m in ["linear", "corrected", "bidirectional", "lora", "kalman"]:
                    gaps.append(
                        (
                            ds,
                            row.split,
                            row.withheld,
                            row.series,
                            kind,
                            m,
                            abs(getattr(row, m) - row.truth),
                        )
                    )
    df = pd.concat(tables, ignore_index=True)
    df.to_csv(folder / "metrics.csv", index=False)
    pd.DataFrame(contrasts).to_csv(folder / "paired.csv", index=False)
    gaps = pd.DataFrame(
        gaps, columns="dataset split withheld series gap method ae".split()
    )
    keys = ["dataset", "split", "withheld", "gap", "method"]
    g = gaps.groupby(keys + ["series"]).ae.mean().groupby(keys).agg(["mean", "size"])
    g.join(gaps.groupby(keys).ae.count().rename("points")).to_csv(
        folder / "gap_lengths.csv"
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, ds in zip(axes, ["tycho", "cdc"]):
        sub = df.query(
            "dataset==@ds and panel=='full' and split=='test' and cohort=='seen' and condition!='all'"
        )
        sub = sub[
            sub.method.isin(["linear", "kalman", "bidirectional", "corrected", "lora"])
        ]
        sub.pivot(index=["condition", "rate"], columns="method", values="mae").plot(
            ax=ax, marker="o", ms=3
        )
        ax.set_xticks(
            range(10),
            [f"{a}\n{b:.0%}" for a, b in sorted(set(zip(sub.condition, sub.rate)))],
            rotation=45,
            ha="right",
            fontsize=7,
        )
        ax.set_title(ds.upper())
        ax.set_ylabel("MAE (cases)" if ds == "tycho" else "MAE (log concentration)")
        ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(folder / "test_mae.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
