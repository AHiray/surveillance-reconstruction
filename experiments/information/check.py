"""Verify source labels, common targets and the information boundary of a reconstruction."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from information import (
    HERE,
    ROOT,
    BaseChronosPipeline,
    LENGTHS,
    collect,
    data,
    estimate,
    forecast,
)


def run():
    values, cohort = data()
    assert not (set(cohort["donors"]) & set(cohort["development"] + cohort["final"]))
    assert set(cohort["development"]).isdisjoint(cohort["final"])
    model = BaseChronosPipeline.from_pretrained(
        str(ROOT / "models/chronos-bolt-small"),
        device_map="cuda" if torch.cuda.is_available() else "cpu",
        torch_dtype=torch.float32,
    )
    for stage, folder in [("dev", "development"), ("final", "evaluation")]:
        ctx, labels, audit = collect(values, cohort, stage)
        df = pd.read_csv(HERE / folder / "points.csv.gz")
        for length in LENGTHS:
            p = (
                df[df.length == length]
                .sort_values(["window", "h"])
                .reset_index(drop=True)
            )
            pd.testing.assert_frame_equal(labels, p[labels.columns], check_dtype=False)
        row = labels.iloc[0]
        a = values.index.get_loc(pd.Timestamp(row.start))
        n = int(row.gap)
        # Modify all finite hidden labels, preserve availability, and overwrite a subsequent visible week.
        alt = values.copy()
        j = alt.columns.get_loc(row.series)
        alt.iloc[a : a + n, j] += 100000
        alt.iloc[a + n + 8, j] = 54321
        ctx2, targets, _ = collect(alt, cohort, stage)
        for first, second in zip(ctx[0], ctx2[0]):
            np.testing.assert_allclose(first, second, equal_nan=True)
        assert targets.truth.iloc[0] != labels.truth.iloc[0]
        left, right, *_ = ctx[0]
        f = forecast(model, [left[-26:]])[0]
        pad = forecast(model, [np.r_[np.full(130, np.nan), left[-26:]]])[0]
        np.testing.assert_allclose(f, pad, rtol=0.0001, atol=0.005)
        rev = forecast(model, [right[::-1]])[0]
        est = estimate(ctx[0], 26, f, rev)
        example = df.query("window==0 and length==26")
        np.testing.assert_allclose(
            est["chronos"][example.h], example.chronos, rtol=0.0001, atol=0.005
        )
        print(
            stage,
            len(ctx),
            "gaps,",
            len(labels),
            "targets identical across lengths; information boundary verified",
        )


if __name__ == "__main__":
    run()
