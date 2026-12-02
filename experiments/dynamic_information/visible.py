"""Exploratory grouping from the two closest retained reports on each flank."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from oracle import interior
from decompose import analyze


def run(folder):
    x = np.load(folder / "inputs.npz")["inputs"]
    p = interior(pd.read_csv(folder / "final.csv.gz")).query("gap>=8").copy()
    summaries = []
    for (w, a), g in p.groupby(["window", "left"]):
        b = a + g.gap.iloc[0] + 1
        idx = np.flatnonzero(np.isfinite(x[w]))
        l, r = idx[idx <= a], idx[idx >= b]
        flag = "insufficient"
        if len(l) >= 2 and len(r) >= 2:
            ls = np.sign(x[w, l[-1]] - x[w, l[-2]])
            rs = np.sign(x[w, r[1]] - x[w, r[0]])
            flag = (
                "peak"
                if ls > 0 and rs < 0
                else (
                    "trough"
                    if ls < 0 and rs > 0
                    else "flat" if ls * rs == 0 else "same_direction"
                )
            )
        p.loc[g.index, "support"] = flag
    for (d, s, flag), g in p.groupby(["disease", "split", "support"]):
        summaries.append(
            dict(
                disease=d,
                period=s,
                support=flag,
                gaps=g.groupby(["window", "left"]).ngroups,
                sites=g.series.nunique(),
                **analyze(g),
            )
        )
    pd.DataFrame(summaries).to_csv(folder / "visible_shape.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
