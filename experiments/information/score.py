"""Equal-state endpoints and paired contrasts on the same artificial targets."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

METHODS = "linear kalman fourier anniversary forward chronos reversed_remote peer reversed_peer".split()


def errors(q, m):
    group = q.window
    e = q[m] - q.truth
    level = e.groupby(group).transform("mean")
    t = q.h - q.h.groupby(group).transform("mean")
    slope = (
        t
        * (t * e).groupby(group).transform("sum")
        / t.pow(2).groupby(group).transform("sum")
    )
    curve = e - level - slope
    v = (
        pd.DataFrame(
            dict(
                mae=e.abs(),
                mse=e**2,
                level=level**2,
                slope=slope**2,
                curvature=curve**2,
            )
        )
        .groupby(q.series)
        .mean()
    )
    assert np.allclose(v.mse, v.level + v.slope + v.curvature)
    return v.assign(rmse=np.sqrt(v.mse))


def summarize(dest):
    df = pd.read_csv(dest / "points.csv.gz")
    stats = []
    paired = []
    support = []
    for (period, gap), frame in [
        ((p, k), q)
        for p, g in df.groupby("period")
        for k, q in [("all", g), *g.groupby("gap")]
    ]:
        store = {}
        for length, g in frame.groupby("length"):
            g = g.sort_values(["window", "h"])
            gt = g.groupby("window")
            sites = gt.series.first()
            nonflat = gt.truth.nunique() > 1
            pt = g.loc[gt.truth.idxmax()].set_index("window").h
            support.append(
                dict(
                    period=period,
                    gap=gap,
                    length=length,
                    windows=g.window.nunique(),
                    sites=g.series.nunique(),
                    points=len(g),
                    left_reports=gt.left_reports.first().mean(),
                    lag_coverage=g.lag_supported.mean(),
                    peer_coverage=(
                        g.donor_count.gt(0).mean() if length == 104 else np.nan
                    ),
                    mean_donors=(g.donor_count.mean() if length == 104 else np.nan),
                )
            )
            for m in METHODS:
                if g[m].isna().all():
                    continue
                assert np.isfinite(g[m]).all()
                v = errors(g, m)
                store[length, m] = v
                pred = g.loc[gt[m].idxmax()].set_index("window").h
                mag = (gt[m].max() - gt.truth.max()).abs()
                stats.append(
                    dict(
                        period=period,
                        gap=gap,
                        length=length,
                        method=m,
                        **v.mean().to_dict(),
                        peak_time=(pred - pt)
                        .abs()[nonflat]
                        .groupby(sites)
                        .mean()
                        .mean(),
                        peak_magnitude=mag.groupby(sites).mean().mean(),
                        n_peaks=nonflat.sum(),
                    )
                )
        contrasts = [((k, m), (26, m)) for k in [52, 104, 156] for m in METHODS[:6]]
        contrasts += [((l, "chronos"), (l, "fourier")) for l in [26, 52, 104, 156]]
        contrasts += [
            ((156, "chronos"), (156, "reversed_remote")),
            ((104, "peer"), (104, "fourier")),
            ((104, "peer"), (104, "reversed_peer")),
        ]
        for a, b in contrasts:
            dif = store[a] - store[b]
            ci = np.quantile(
                np.random.default_rng(37)
                .choice(dif.mae, (4000, len(dif)))
                .mean(axis=1),
                [0.025, 0.975],
            )
            paired.append(
                dict(
                    period=period,
                    gap=gap,
                    first=f"{a[1]}_{a[0]}",
                    second=f"{b[1]}_{b[0]}",
                    **dif.mean().to_dict(),
                    low=ci[0],
                    high=ci[1],
                    wins=(dif.mae < 0).sum(),
                    sites=len(dif),
                )
            )
    for name, rows in [("scores", stats), ("pairs", paired), ("support", support)]:
        pd.DataFrame(rows).to_csv(dest / f"{name}.csv", index=False)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
