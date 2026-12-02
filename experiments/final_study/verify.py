"""Verify the application against the snapshot and frozen model at a real origin."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from scipy.linalg import toeplitz
from application import HERE, W, METHODS, method, windows, fills, forecast, summarize


def main(dest, snap):
    meta = json.loads((snap / "selection.json").read_text())
    selected = [s["stream_id"] for s in meta]
    obs = pd.read_csv(snap / "observations.csv.gz", parse_dates=["date"])
    xs, labels, audit = windows(obs, selected)
    p = pd.read_csv(dest / "forecasts.csv.gz")
    pd.testing.assert_frame_equal(labels, p[labels.columns], check_dtype=False)
    pd.testing.assert_frame_equal(
        audit, pd.read_csv(dest / "audit.csv"), check_dtype=False
    )
    # Independent keyed join catches calendar index or horizon shifts.
    actual = p.merge(
        obs.assign(target_date=obs.date.dt.strftime("%Y-%m-%d")).rename(
            columns={"stream_id": "site"}
        ),
        on=["site", "target_date"],
        how="left",
        validate="many_to_one",
    )
    assert actual.label_exact.eq(1).all()
    np.testing.assert_allclose(actual.truth, actual.y)
    assert (
        (pd.to_datetime(p.target_date) - pd.to_datetime(p.origin))
        .dt.days.eq(p.lead)
        .all()
    )
    z = np.load(dest / "inputs.npz")
    np.testing.assert_equal(xs, z["raw"])
    scores, _, _ = summarize(p)
    pd.testing.assert_frame_equal(scores, pd.read_csv(dest / "scores.csv"))
    row = p.iloc[0]
    altered = obs.copy()
    changed = (altered.stream_id == row.site) & (
        altered.date > pd.Timestamp(row.origin)
    )
    altered.loc[changed, "y"] += 100.0
    xx, new_labels, _ = windows(altered, selected)
    w = int(row.window)
    np.testing.assert_equal(xx[w], xs[w])
    assert not np.isclose(new_labels.iloc[0].truth, row.truth)
    model = method.prev.BaseChronosPipeline.from_pretrained(
        str(method.old.ROOT / "models/chronos-bolt-small"),
        device_map="cuda" if torch.cuda.is_available() else "cpu",
        torch_dtype=torch.float32,
    )
    spec = json.loads((dest / "fit.json").read_text())
    K = (1 - spec["shrink"]) * toeplitz(spec["rho"]) + spec["shrink"] * np.eye(W)
    with patch.object(method, "WIDTH", W):
        mats = fills(model, xx[[w]], K)
    at = p[p.window == w]
    for name, mat in mats.items():
        np.testing.assert_allclose(mat[0], z[name][w], equal_nan=True, atol=2e-5)
        np.testing.assert_allclose(
            forecast(model, mat)[0, at.lead - 1], at[name], atol=2e-5
        )
    assert np.isfinite(p[METHODS].values).all()
    print(
        f"Verified {len(p)} target instances and {len(xs)} origins; forecasts reproduced after future-value perturbation."
    )


if __name__ == "__main__":
    main(
        Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "snapshot"
    )
