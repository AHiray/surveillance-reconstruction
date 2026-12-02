"""Post-hoc same-date mask-length check and controlled remote-content ablation."""

import numpy as np
import pandas as pd
import torch
from information import HERE, ROOT, PERIODS, BaseChronosPipeline, data, forecast


def main():
    values, cohort = data()
    model = BaseChronosPipeline.from_pretrained(
        str(ROOT / "models/chronos-bolt-small"),
        device_map="cuda" if torch.cuda.is_available() else "cpu",
        torch_dtype=torch.float32,
    )
    jobs = []
    for stage in PERIODS:
        for start, end in PERIODS[stage]:
            ix = np.flatnonzero(
                (values.index >= str(start)) & (values.index < str(end))
            )
            for s in cohort["development" if stage == "dev" else "final"]:
                y = values[s].to_numpy()
                for i in ix[::26]:
                    if i + 25 > ix[-1]:
                        continue
                    a = i + 6
                    l = y[a - 52 : a]
                    t = y[a : a + 8]
                    if not (
                        np.isfinite(l[-1])
                        and np.isfinite(l[-26:]).sum() >= 4
                        and np.isfinite(t).sum() >= 4
                        and np.isfinite(y[a : a + 12]).sum() >= 6
                        and np.isfinite(y[[a + 8, a + 12]]).all()
                    ):
                        continue
                    jobs.append(
                        (
                            start,
                            s,
                            values.index[a],
                            l,
                            t,
                            [y[a + n : a + n + 8][::-1] for n in (8, 12)],
                        )
                    )
    ls = np.stack([j[3] for j in jobs])
    flat = ls.copy()
    shuffled = ls.copy()
    for i, r in enumerate(ls[:, :26]):
        ix = np.flatnonzero(np.isfinite(r))
        if len(ix):
            flat[i, ix] = r[ix].mean()
            shuffled[i, ix] = r[ix][::-1]
    forwards = {
        m: forecast(model, x)
        for m, x in [
            ("26", ls[:, -26:]),
            ("52", ls),
            ("flat", flat),
            ("reverse_values", shuffled),
        ]
    }
    rows = []
    for j, n in enumerate([8, 12]):
        rs = forecast(model, [g[-1][j] for g in jobs])
        for i, (period, s, date, _, truth, _) in enumerate(jobs):
            for h in np.flatnonzero(np.isfinite(truth)):
                z = (h + 1) / (n + 1)
                est = {
                    m: max(0, (1 - z) * f[i, h] + z * rs[i, n - 1 - h])
                    for m, f in forwards.items()
                }
                rows.append(
                    dict(
                        period=period,
                        series=s,
                        start=date.date(),
                        half=1 + (date.month > 6),
                        gap=n,
                        h=h,
                        truth=truth[h],
                        **est,
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "sensitivity_points.csv.gz", index=False)
    methods = list(forwards)
    for m in methods:
        out[m] = (out[m] - out.truth).abs()
    tab = (
        out.groupby(["period", "half", "gap", "series"])[methods]
        .mean()
        .groupby(level=[0, 1, 2])
        .mean()
    )
    support = out.groupby(["period", "half", "gap"]).agg(
        sites=("series", "nunique"), points=("h", "size")
    )
    tab.join(support).to_csv(HERE / "sensitivity.csv")


if __name__ == "__main__":
    main()
