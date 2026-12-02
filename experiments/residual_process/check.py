import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
import torch
from experiment import WIDTH, external, reconstruct, prev, old


def run(folder):
    q = pd.read_csv(folder / "final.csv.gz", dtype={"split": str})
    x, raw, audit, digest = external()
    pd.testing.assert_frame_equal(q[raw.columns], raw, check_dtype=False)
    np.testing.assert_allclose(
        x, np.load(folder / "inputs.npz")["inputs"], equal_nan=True
    )
    assert not q.duplicated(["window", "t"]).any() and np.isnan(x[q.window, q.t]).all()
    assert digest == (folder / "snapshot.sha256").read_text().strip()
    for _, g in raw.drop_duplicates(["series", "start"]).groupby("series"):
        times = np.sort(pd.to_datetime(g.start).values)
        assert (np.diff(times) >= np.timedelta64(26 * 7, "D")).all()
    for _, g in raw.groupby("split"):
        assert pd.to_datetime(g.start).max() + pd.Timedelta(weeks=25) < pd.Timestamp(
            str(int(g.split.iloc[0]) + 2)
        )
    spec = json.loads((folder / "model.json").read_text())
    K = toeplitz(spec["rho"]) * (1 - spec["shrink"]) + np.eye(WIDTH) * spec["shrink"]
    np.linalg.cholesky(K)
    m = prev.BaseChronosPipeline.from_pretrained(
        str(old.ROOT / "models/chronos-bolt-small"),
        device_map="cuda",
        torch_dtype=torch.float32,
    )
    series = np.arange(40, dtype=float) ** 1.5
    query = pd.DataFrame({"window": [0], "t": [10]})

    def predict(data):
        visible = data[:WIDTH].copy()
        visible[6:16] = np.nan
        return reconstruct(m, visible[None], query, dict(test=(K, False)))["test"]

    y = predict(series)
    series[6:16] += 10000
    series[26:] += 10000
    np.testing.assert_allclose(y, predict(series), rtol=0, atol=0)
    series[17] += 250
    assert not np.allclose(y, predict(series))
    print(
        f"{len(raw)} external labels and masks verified; hidden/outside perturbation invariant, opposite observation effective."
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
