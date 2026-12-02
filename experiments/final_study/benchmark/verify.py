"""Verify new baselines on development examples and audit the external result keys."""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from run import DEV, PANEL, EXP, MAIN, ABLATION, structures, weights


def check(dest):
    p = pd.read_csv(dest / "predictions.csv.gz")
    ref = pd.read_csv(PANEL / "final.csv.gz")
    key = "split series start condition rate seed window t truth gap".split()
    pd.testing.assert_frame_equal(p[key], ref[key])
    assert len(p) == 15928 and np.isfinite(p[MAIN + ABLATION]).all().all()
    val = pd.read_csv(PANEL / "validation.csv.gz").sort_values(["window", "t"])
    groups = val.groupby("condition").window.first().values
    q = val[val.window.isin(groups)]
    x = np.load(DEV / "tycho_inputs.npz")["inputs"]
    left, gap = structures(x, q)
    directional = np.where(
        gap > 0, q.F.clip(lower=0), np.where(left < 0, q.linear, q.bidirectional)
    )
    np.testing.assert_allclose(directional, q.forward, atol=0.002, rtol=0.0001)
    sys.path.insert(0, str(EXP / "conditioning"))
    from moment_external import MOMENTPipeline, reconstruct

    m = (
        MOMENTPipeline.from_pretrained(os.environ["MOMENT_PATH"])
        .to("cuda" if torch.cuda.is_available() else "cpu")
        .eval()
    )
    ids, ix = np.unique(q.window, return_inverse=True)
    est = reconstruct(m, x[ids])[ix, q.t]
    np.testing.assert_allclose(est, q.moment, rtol=0.0002, atol=0.002)
    # Independent ordinary-kriging system with an unbiasedness constraint.
    o = np.array([1, 4, 8, 19, 25])
    d = np.sqrt(3) * np.abs(np.arange(26)[:, None] - o) / 16
    cov = (1 + d) * np.exp(-d)
    aug = np.ones((len(o) + 1, len(o) + 1))
    aug[:-1, :-1] = cov[o] + 0.01 * np.eye(len(o))
    aug[-1, -1] = 0
    rhs = np.vstack([cov.T, np.ones(26)])
    np.testing.assert_allclose(
        weights(tuple(o), 16, 0.01), np.linalg.solve(aug, rhs)[:-1].T, atol=1e-11
    )
    print(
        f"Verified {len(p)} matched targets and {len(q)} archived validation predictions for MOMENT and forward Chronos."
    )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
