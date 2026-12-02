from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "residual_process/panel"


def interior(frame):
    p = frame[frame.gap > 0].copy()
    p["left"] = (p.t - p.z * (p.gap + 1)).round().astype(int)
    return p.sort_values(["window", "left", "t"])


def diagnose(p):
    p = p.copy()
    keys = [p.window, p.left]
    d = p.process - p.kalman
    y = p.truth - p.kalman
    err_k = y.abs()
    err_c = (p.process - p.truth).abs()
    means = lambda a: a.groupby(keys).transform("mean")
    choice = means(err_c) < means(err_k)
    p["oracle"] = np.where(choice, p.process, p.kalman)
    stats = dict(
        points=len(p),
        gaps=p.groupby(["window", "left"]).ngroups,
        sites=p.series.nunique(),
    )
    for m in ["kalman", "process", "oracle"]:
        stats[m] = (p[m] - p.truth).abs().groupby(p.series).mean().mean()
    stats["potential"] = 1 - stats["oracle"] / min(stats["kalman"], stats["process"])
    stats["chronos_win_gap_fraction"] = choice.groupby(keys).first().mean()
    # Same gap's constant offset removed from both the correction and target.
    u = d - means(d)
    v = y - means(y)
    for tag, a, b in [
        ("level", d, y),
        ("centered", u, v),
        ("change", d.groupby(keys).diff(), y.groupby(keys).diff()),
    ]:
        q = pd.DataFrame(dict(a=a, b=b, site=p.series)).dropna()
        cor = [
            g.a.rank().corr(g.b.rank())
            for _, g in q.groupby("site")
            if g.a.nunique() > 1 and g.b.nunique() > 1
        ]
        stats[tag + "_rank"] = np.mean(cor) if cor else np.nan
        stats[tag + "_mae_gain"] = (
            (q.b.abs() - (q.b - q.a).abs()).groupby(q.site).mean().mean()
        )
    return stats


def main():
    rows = []
    for name in ["validation", "final"]:
        p = pd.read_csv(PREV / f"{name}.csv.gz")
        for split, q in interior(p).groupby("split"):
            for tag, g in [("long", q[q.gap >= 8]), ("interior", q)]:
                rows.append(dict(panel=str(split), subset=tag, **diagnose(g)))
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "development_oracle.csv", index=False)
    print(df.query("subset=='long'").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
