"""Repeat the existing controls with identical observation masks across training seeds."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from compare_routes import ARCHIVE, KEY, PROTOCOLS

sys.path.insert(0, str(ARCHIVE.parent))
from models import train_predict
from protocol import CONFIG, panel, source

SEEDS = (8803, 8804, 8805)
MODELS = ("grid_gru", "no_time_gru", "time_gru")


def load(protocol, end=None):
    domain = "tycho" if protocol == "tycho" else "cdc"
    lock = json.loads((ARCHIVE / protocol / "lock.json").read_text())
    CONFIG.update(lock["config"])
    if end:
        CONFIG[domain]["end"] = end
    grid, streams, digest = source(domain)
    assert list(streams) == lock["streams"] and digest == lock["sha256"]
    rows, _ = panel(domain, grid, streams)
    return rows


def predictions(rows, output, method, seed):
    records = []
    for i, pred in output.items():
        r = rows[i]
        records.append(
            dict(
                stream=r["stream"],
                origin=r["origin"],
                condition=r["condition"],
                split=r["split"],
                method=method,
                seed=seed,
                mae=np.nanmean(abs(pred - r["truth"])),
                targets=json.dumps(
                    [float(v) if np.isfinite(v) else None for v in r["truth"]]
                ),
                prediction=json.dumps(pred.tolist()),
            )
        )
    return pd.DataFrame(records)


def run(dest):
    dest.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    frames = []
    for protocol in PROTOCOLS:
        rows = load(protocol)
        archived = pd.read_csv(ARCHIVE / protocol / "origins.csv.gz")
        ref = archived.query("method in @MODELS").copy()
        frames.append(
            ref[KEY + ["split", "method", "mae", "targets", "prediction"]].assign(
                protocol=protocol, seed=8803
            )
        )
        for seed in SEEDS[1:]:
            CONFIG["seed"] = seed  # after panel construction
            for method in MODELS:
                pred, _ = train_predict(rows, method)
                frame = predictions(rows, pred, method, seed)
                expected = ref[ref.method == method].set_index(KEY).targets.sort_index()
                pd.testing.assert_series_equal(
                    frame.set_index(KEY).targets.sort_index(), expected
                )
                frames.append(frame.assign(protocol=protocol))
    all_rows = pd.concat(frames, ignore_index=True)
    all_rows.to_csv(dest / "origins.csv.gz", index=False)
    scores = all_rows.groupby(
        ["protocol", "split", "seed", "condition", "method", "stream"]
    ).mae.mean()
    scores.groupby(level=[0, 1, 2, 3, 4]).mean().unstack("method").to_csv(
        dest / "scores.csv"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    run(parser.parse_args().dest)
