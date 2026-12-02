"""Time-indexed TabPFN-v2 on the first eligible tile of each validation/test series."""

import os
from pathlib import Path
import numpy as np
import pandas as pd
from tabpfn import TabPFNRegressor


def run(folder, ds):
    p = (
        pd.read_csv(folder / f"{ds}_points.csv.gz")
        .query("split != 'train' and seed == 37")
        .copy()
    )
    p = p[p.start == p.groupby(["split", "series"]).start.transform("min")]
    inputs = np.load(folder / f"{ds}_inputs.npz")["inputs"]
    reg = TabPFNRegressor(
        model_path=os.environ["TABPFN_PATH"],
        device="cuda",
        n_estimators=1,
        random_state=37,
    )
    t = np.arange(inputs.shape[1])
    period = 52 if ds == "tycho" else 7
    X = np.stack(
        [t / len(t), np.cos(2 * np.pi * t / period), np.sin(2 * np.pi * t / period)],
        axis=1,
    )
    for w, frame in p.groupby("window"):
        x = inputs[w]
        o = np.isfinite(x)
        value = (
            np.full(len(frame), x[o][0])
            if np.ptp(x[o]) == 0
            else reg.fit(X[o], x[o]).predict(X[frame.t])
        )
        p.loc[frame.index, "tabpfn"] = np.maximum(value, 0)
    p.to_csv(folder / f"{ds}_tabular_subset.csv.gz", index=False)
    print(ds, len(p), flush=True)


if __name__ == "__main__":
    import sys

    for dataset in sys.argv[2:]:
        run(Path(sys.argv[1]), dataset)
