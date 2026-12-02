"""Rebuild the external panel and exercise conditioning with hidden values perturbed."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from study import data, tiles, model, predictions
from oracle import interior


def run(dest):
    ids = json.loads((dest / "cohorts.json").read_text())
    xs, raw, audit = tiles(data(), ids)
    p = pd.read_csv(dest / "final.csv.gz", dtype={"split": str})
    raw.start = raw.start.astype(str)
    pd.testing.assert_frame_equal(raw, p[raw.columns], check_dtype=False)
    np.testing.assert_allclose(
        xs, np.load(dest / "inputs.npz")["inputs"], equal_nan=True
    )
    assert np.isnan(xs[p.window, p.t]).all() and not p.duplicated(["window", "t"]).any()
    for _, g in p.drop_duplicates(["series", "disease", "start"]).groupby(
        ["disease", "series"]
    ):
        assert (
            np.diff(np.sort(pd.to_datetime(g.start).values))
            >= np.timedelta64(26 * 7, "D")
        ).all()
    for w, g in interior(p).groupby("window"):
        for left, gap in g.groupby("left"):
            x = xs[w]
            right = int(left + gap.gap.iloc[0] + 1)
            assert (
                np.isfinite(x[[left, right]]).all()
                and np.isnan(x[left + 1 : right]).all()
            )
    gaps = pd.read_csv(dest / "long_gap_errors.csv.gz")
    assert (gaps.ae_c - gaps.ae_k + gaps.benefit).abs().max() < 1e-8
    for _, g in gaps.groupby(["disease", "period"]):
        assert not g.duplicated(["window", "left"]).any()
    m = model()
    fit = json.loads((dest / "fit.json").read_text())

    def infer(raw):
        x = raw[:26].copy()
        x[7:17] = np.nan
        keys = pd.DataFrame(dict(window=[0], t=[12]))
        return predictions(keys, x[None], m, fit)

    raw = np.arange(35.0) ** 1.2
    first = infer(raw)
    raw[7:17] = 12345
    raw[26:] = 23456
    pd.testing.assert_frame_equal(first, infer(raw))
    print(
        len(p),
        "exact external masked labels verified; unique gaps, tiles and hidden/outside perturbation checks passed.",
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
