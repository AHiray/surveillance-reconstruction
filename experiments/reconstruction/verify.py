"""Audit the scored reports, release boundaries, series exclusion and result joins."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from run import CONFIG, PERIODS, source, mask


def verify(folder, ds):
    if ds == "tycho":
        CONFIG[ds]["end"] = "1963-12-31"
    dates, streams, _ = source(ds)
    points = pd.read_csv(folder / f"{ds}_points.csv.gz")
    xs = np.load(folder / f"{ds}_inputs.npz")["inputs"]
    width = xs.shape[1]
    assert not set(points.query("withheld").series) & set(
        points.query("split != 'test'").series
    )
    for sid, tiles in points.drop_duplicates(["series", "start"]).groupby("series"):
        offsets = dates.get_indexer(pd.to_datetime(tiles.start))
        assert (np.diff(np.sort(offsets)) >= width).all()
    for w, group in points.groupby("window"):
        row = group.iloc[0]
        start = dates.get_loc(row.start)
        stop = start + width
        lower, upper = PERIODS[ds][["train", "validation", "test"].index(row.split)]
        assert (
            pd.Timestamp(lower) <= dates[start] <= dates[stop - 1] < pd.Timestamp(upper)
        )
        src = streams[row.series].iloc[start:stop]
        raw = src.y.where(src.label_exact.eq(1)).to_numpy(float, copy=True)
        obs = np.flatnonzero(np.isfinite(raw))
        targets = mask(
            obs, row.rate, row.condition, row.series + str(dates[start]), row.seed
        )
        np.testing.assert_array_equal(targets, group.t)
        np.testing.assert_allclose(raw[targets], group.truth)
        raw[targets] = np.nan
        np.testing.assert_allclose(raw, xs[w], equal_nan=True)
    for tag in ["lora", "lora_seed89", "tabular_subset"]:
        frame = pd.read_csv(folder / f"{ds}_{tag}.csv.gz")
        keys = ["window", "t"]
        matched = points.merge(frame, on=keys, validate="one_to_one")
        assert len(matched) == len(frame)
        assert np.isfinite(frame["tabpfn" if tag == "tabular_subset" else "lora"]).all()
        if tag.startswith("lora"):
            assert len(frame) == len(points)
    print(ds, len(points), "hidden report instances verified")


if __name__ == "__main__":
    for ds in PERIODS:
        verify(Path(sys.argv[1]), ds)
