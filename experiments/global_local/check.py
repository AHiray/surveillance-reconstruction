"""Verify the information interventions and the complete paired target panel."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from context import ARMS, RANDOM, SEEDS, transform, panel, window_data


def run(stage, dest):
    src = np.arange(150, dtype=float)
    l, r, y = window_data(src, 108, 12)
    alt = src.copy()
    alt[108:120] += 999
    alt[128:] += 999
    l2, r2, y2 = window_data(alt, 108, 12)
    np.testing.assert_equal(l, l2)
    np.testing.assert_equal(r, r2)
    assert (y != y2).all()
    ctx, labels, audit = panel(stage)
    df = pd.read_csv(dest / "points.csv.gz")
    pd.testing.assert_frame_equal(audit, pd.read_csv(dest / "audit.csv"))
    for (arm, seed), g in df.groupby(["arm", "seed"]):
        pd.testing.assert_frame_equal(
            g[labels.columns].reset_index(drop=True), labels, check_dtype=False
        )
        assert np.isfinite(g[["chronos", "seasonal"]]).all().all()
    for arm in ARMS:
        seeds = SEEDS if arm in RANDOM else [0]
        assert set(df.loc[df.arm == arm, "seed"]) == set(seeds)
        for l, r, n, a, s in ctx:
            for seed in seeds:
                x = transform(l, a, s, arm, seed)
                np.testing.assert_equal(x[-26:], l[-26:])
                y = l[:78]
                z = x[:78]
                mask = np.isfinite(y)
                if arm == "no_remote":
                    assert np.isnan(z).all()
                    continue
                np.testing.assert_equal(np.isfinite(z), mask)
                np.testing.assert_allclose(y[mask].mean(), z[mask].mean())
                if arm not in ("mean", "climate"):
                    np.testing.assert_equal(np.sort(y[mask]), np.sort(z[mask]))
                if arm in ("phase_shuffle", "climate"):
                    phase = ((a - 104 + np.arange(78)) % 52) // 4
                    for k in np.unique(phase[mask]):
                        ix = (phase == k) & mask
                        np.testing.assert_allclose(y[ix].mean(), z[ix].mean())
                        if arm == "phase_shuffle":
                            np.testing.assert_equal(np.sort(y[ix]), np.sort(z[ix]))
    assert len(df) == len(labels) * (len(ARMS) - len(RANDOM) + len(RANDOM) * len(SEEDS))
    print(
        stage,
        len(labels),
        "source targets,",
        len(ctx),
        "windows; counts, masks, values, calendar bins and pairing verified",
    )


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]))
