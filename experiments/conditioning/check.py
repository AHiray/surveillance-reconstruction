"""Rebuild external targets, verify time/series boundaries and synthetic conditioning."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from run_stage import ARCHIVE, BaseChronosPipeline, extend, features, old


def verify(folder):
    for ds in ("tycho", "cdc"):
        orig = pd.read_csv(ARCHIVE / f"{ds}_points.csv.gz", usecols=["series"])
        xs, p, _ = extend(ds, set(orig.series))
        actual = pd.read_csv(folder / f"{ds}_external.csv.gz")
        pd.testing.assert_frame_equal(p, actual[p.columns], check_dtype=False)
        np.testing.assert_allclose(
            xs, np.load(folder / f"{ds}_external_inputs.npz")["inputs"], equal_nan=True
        )
        assert np.isnan(xs[p.window, p.t]).all()
        assert not p.duplicated(["window", "t"]).any()
        for s, g in p.drop_duplicates(["series", "start"]).groupby("series"):
            dates = np.sort(pd.to_datetime(g.start).values)
            assert (
                np.diff(dates)
                >= np.timedelta64(xs.shape[1] * (7 if ds == "tycho" else 1), "D")
            ).all()
        assert set(p[p.split.str.contains("additional")].series).isdisjoint(orig.series)
        edge = actual[actual.gap == 0]
        for m in ("adaptive", "multi", "corrected", "hybrid"):
            np.testing.assert_allclose(edge[m], edge.bidirectional)
        print(ds, len(p), "external hidden targets checked")
    bolt = BaseChronosPipeline.from_pretrained(
        str(old.ROOT / "models/chronos-bolt-small"),
        device_map="cuda",
        torch_dtype=torch.float32,
    )
    raw = np.arange(30, dtype=float) ** 1.2

    def infer(raw):
        x = raw[:26].copy()
        x[8:15] = np.nan
        keys = pd.DataFrame({"window": [0], "t": [11]})
        return features(x[None], keys, bolt)

    first = infer(raw)
    raw[8:15] += 1e5
    raw[26:] += 1e6
    pd.testing.assert_frame_equal(first, infer(raw))
    raw[16] += 100
    assert not np.isclose(first.innovation.iloc[0], infer(raw).innovation.iloc[0])
    print(
        "Hidden/outside perturbation retained estimates; second right anchor changed correction signal."
    )


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
