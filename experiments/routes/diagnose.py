"""Check where normalized training loss and the forecast endpoint put their weight."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from controls import ARCHIVE, PROTOCOLS, KEY, load


def diagnose(dest):
    out = []
    for protocol in PROTOCOLS:
        rows = load(protocol)
        desc = []
        for r in rows:
            if r["split"] == "test":
                continue
            visible = r["x"][np.isfinite(r["x"])]
            if not len(visible):
                continue
            desc.append(
                dict(
                    stream=r["stream"],
                    origin=r["origin"],
                    condition=r["condition"],
                    split=r["split"],
                    scale=max(0.1, np.abs(visible).mean()),
                    n_exact=np.isfinite(r["truth"]).sum(),
                )
            )
        info = pd.DataFrame(desc)
        train = info[info.split == "train"]
        val = info[info.split == "validation"].copy()
        cut = train.scale.quantile(0.75)
        val["band"] = np.where(val.scale >= cut, "high", "other")
        baseline = pd.read_csv(ARCHIVE / protocol / "origins.csv.gz").query(
            "split=='validation' and method in ['time_gru','no_time_gru']"
        )
        val = val.merge(
            baseline[KEY + ["method", "mae"]], on=KEY, validate="one_to_many"
        )
        for method, g in val.groupby("method"):
            w = 1 / g.groupby("stream").mae.transform("size")
            # For each available label, normalized batch MAE uses inverse scale.
            norm_weight = g.n_exact / g.scale
            for band, t in g.groupby("band"):
                ix = t.index
                out.append(
                    dict(
                        protocol=protocol,
                        method=method,
                        band=band,
                        train_q75=cut,
                        windows=len(t),
                        metric_weight=w[ix].sum() / w.sum(),
                        legacy_loss_weight=norm_weight[ix].sum() / norm_weight.sum(),
                        share_macro_error=(w[ix] * t.mae).sum() / (w * g.mae).sum(),
                        weighted_mae=np.average(t.mae, weights=w[ix]),
                    )
                )
    pd.DataFrame(out).to_csv(dest, index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    diagnose(p.parse_args().output)
