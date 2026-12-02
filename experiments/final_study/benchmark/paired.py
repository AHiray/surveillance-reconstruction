"""Paired jurisdiction bootstrap, conditional on the archived models and panels."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
MAIN = ["mean", "linear", "pchip", "kalman", "gp", "moment", "process"]


def main():
    p = pd.read_csv(RESULTS / "predictions.csv.gz")
    methods = MAIN + ["bidirectional"]
    assert not p.duplicated(["window", "t"]).any()
    assert np.isfinite(p[methods + ["truth"]]).all().all()
    archived = pd.read_csv(RESULTS / "scores.csv").set_index(
        ["period", "subset", "method"]
    )
    rows = []
    for year, panel in p.groupby("split"):
        for subset, q in [("all", panel), ("long", panel[panel.gap >= 8])]:
            err = q[methods].sub(q.truth, axis=0)
            mae = err.abs().groupby(q.series).mean()
            rmse = err.pow(2).groupby(q.series).mean().pow(0.5)
            draws = np.random.default_rng(37).integers(len(mae), size=(4000, len(mae)))
            for metric, scores in [("mae", mae), ("rmse", rmse)]:
                values = scores.mean()
                np.testing.assert_allclose(
                    values, archived.loc[(year, subset), metric].loc[methods]
                )
                rank = int(values[MAIN].rank(method="min")["process"])
                for ref in ["kalman", "bidirectional"]:
                    delta = (scores.process - scores[ref]).to_numpy()
                    lo, hi = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
                    rows.append(
                        dict(
                            period=year,
                            subset=subset,
                            metric=metric,
                            reference=ref,
                            difference=delta.mean(),
                            low=lo,
                            high=hi,
                            jurisdictions=len(scores),
                            targets=len(q),
                            main_rank=rank,
                        )
                    )
    results = pd.DataFrame(rows)
    old = pd.read_csv(HERE.parents[1] / "residual_process/panel/pairs.csv")
    old = old[
        old.split.isin(["1966", "1968"])
        & old.subset.isin(["all", "long"])
        & old.a.eq("process")
        & old.b.eq("kalman")
    ].assign(period=lambda d: d.split.astype(int))
    matched = results.query("metric == 'mae' and reference == 'kalman'").merge(
        old, on=["period", "subset"], validate="one_to_one"
    )
    assert len(matched) == 4
    np.testing.assert_allclose(
        matched[["difference", "low_x", "high_x"]],
        matched[["delta", "low_y", "high_y"]],
    )
    results.to_csv(RESULTS / "paired_intervals.csv", index=False)


if __name__ == "__main__":
    main()
