"""Tycho three-input diagnostic on complete histories with controlled gaps."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "routes"))
from controls import CONFIG, load
from models import features, train_predict

DESIGN = json.loads((HERE / "design.json").read_text())
ARMS = DESIGN["arms"]
LOCATIONS = DESIGN["mask_offsets_from_oldest_zero_based"]


def inputs(raw, start):
    """Build identical post-mask channels and change just the missing values."""
    stop = start + DESIGN["gap_length"]
    x = raw.copy()
    x[start:stop] = np.nan
    z, last, age, scale = features(x, "grid_gru")
    channels = {}
    for arm in ARMS:
        data = z.copy()
        if arm == "none":
            data[start:stop, 0] = 0.0
        elif arm == "restored":
            data[start:stop, 0] = raw[start:stop] / scale
        channels[arm] = (data, last, age, scale)
    endpoint = abs(x[start - 1] - x[stop]) / scale if stop < len(raw) else np.nan
    fill = np.interp(
        np.arange(start, stop), np.flatnonzero(np.isfinite(x)), x[np.isfinite(x)]
    )
    return x, channels, endpoint, float(abs(fill - raw[start:stop]).mean())


def build(smoke):
    rows = load("tycho", end=DESIGN["fresh"][1])
    out, channels, audit = [], {}, []
    for r in rows:
        if r["condition"] != "native":
            continue
        day = r["origin"]
        target_day = (pd.Timestamp(day) + pd.Timedelta(weeks=1)).date().isoformat()
        role = next(
            (
                k
                for k in ["train", "validation", "seen", "fresh"]
                if DESIGN[k][0] <= day and target_day <= DESIGN[k][1]
            ),
            None,
        )
        if role is None or (
            smoke and (role == "fresh" or r["stream"] not in ("CT", "IA"))
        ):
            continue
        raw = r["raw"]
        eligible = bool(np.isfinite(raw).all() and r["exact"].all())
        audit.append(dict(stream=r["stream"], origin=day, role=role, complete=eligible))
        if not eligible:
            continue
        for location, start in LOCATIONS.items():
            x, codes, endpoint, fill_mae = inputs(raw, start)
            for arm in ARMS:
                # Distinct objects let the trainer request the correct representation
                # even when two windows have numerically identical retained reports.
                key = x.copy()
                channels[id(key)] = codes[arm]
                out.append(
                    dict(
                        x=key,
                        truth=r["truth"],
                        stream=r["stream"],
                        origin=day,
                        split=role,
                        location=location,
                        arm=arm,
                        endpoint=endpoint,
                        fill_mae=fill_mae,
                    )
                )
    return out, channels, pd.DataFrame(audit)


def run(dest, smoke):
    dest.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    rows, channels, audit = build(smoke)
    audit.to_csv(dest / "eligibility.csv", index=False)

    def encode(x, _):
        return channels[id(x)]

    unique = {
        (r["stream"], r["origin"], r["location"]): r
        for r in rows
        if r["split"] == "train"
    }
    cutoff = np.nanmedian([r["endpoint"] for r in unique.values()])
    records = []
    costs = []
    for seed in DESIGN["seeds"][: 1 if smoke else 3]:
        CONFIG["seed"] = seed
        for mode, arm in [("shared", None)] + [("separate", a) for a in ARMS]:
            if arm:
                panel = []
                for r in rows:
                    if r["arm"] == arm:
                        panel.extend(
                            [r] * (3 if r["split"] in ("train", "validation") else 1)
                        )
            else:
                panel = rows
            outputs, cost = train_predict(panel, "grid_gru", feature_fn=encode)
            costs.append(dict(seed=seed, mode=mode, arm=arm or "all", **cost))
            assert set(outputs) == {
                i for i, r in enumerate(panel) if r["split"] != "train"
            }
            for i, y in outputs.items():
                r = panel[i]
                # Three identical validation copies in each separate-arm fit.
                if arm and r["split"] == "validation" and i > 0 and panel[i - 1] is r:
                    continue
                records.append(
                    dict(
                        seed=seed,
                        mode=mode,
                        **{
                            k: r[k]
                            for k in (
                                "split",
                                "stream",
                                "origin",
                                "location",
                                "arm",
                                "endpoint",
                                "fill_mae",
                            )
                        },
                        band=(
                            "unsupported"
                            if np.isnan(r["endpoint"])
                            else ("close" if r["endpoint"] <= cutoff else "apart")
                        ),
                        target=r["truth"][0],
                        prediction=float(y[0]),
                        error=abs(y[0] - r["truth"][0])
                    )
                )
    df = pd.DataFrame(records)
    df.to_csv(dest / "predictions.csv.gz", index=False)
    pd.DataFrame(costs).to_csv(dest / "fits.csv", index=False)
    (dest / "metadata.json").write_text(
        json.dumps(dict(endpoint_cutoff=cutoff, design=DESIGN, smoke=smoke), indent=2)
    )
    summarize(df, dest)


def summarize(df, dest):
    keys = ["mode", "split", "seed", "stream", "origin", "location", "band"]
    wide = df.pivot(index=keys, columns="arm", values="error").reset_index()
    assert wide[ARMS].notna().all().all()
    assert df.groupby(keys).target.nunique().eq(1).all()
    assert wide.groupby(keys[:5]).location.nunique().eq(len(LOCATIONS)).all()
    wide["value"] = wide.none - wide.restored
    wide["benefit"] = wide.none - wide.linear
    wide["unrealized"] = wide.linear - wide.restored
    np.testing.assert_allclose(wide.value, wide.benefit + wide.unrealized, atol=1e-8)
    fill = df[df.arm == "linear"][keys + ["fill_mae"]]
    wide = wide.merge(fill, on=keys, validate="one_to_one")
    cols = ARMS + ["value", "benefit", "unrealized", "fill_mae"]
    all_bands = wide.assign(band="all")
    frame = pd.concat([all_bands, wide[wide.band != "unsupported"]])
    skeys = ["mode", "split", "location", "band"]
    g = frame.groupby(skeys + ["seed", "stream"])[cols].mean()
    g.groupby(skeys + ["seed"]).mean().to_csv(dest / "by_seed.csv")
    sites = g.groupby(skeys + ["stream"]).mean()
    sites.to_csv(dest / "by_state.csv")
    sizes = frame.groupby(skeys).size() / df.seed.nunique()
    result = []
    for k, part in sites.groupby(skeys):
        v = part[cols].to_numpy()
        avg = v.mean(axis=0)
        draws = v[
            np.random.default_rng(731).integers(len(v), size=(5000, len(v)))
        ].mean(axis=1)
        record = dict(
            zip(skeys, k),
            windows=int(sizes.loc[k]),
            states=len(v),
            **dict(zip(cols, avg))
        )
        for metric in ["value", "benefit", "unrealized"]:
            j = cols.index(metric)
            record[metric + "_low"], record[metric + "_high"] = np.quantile(
                draws[:, j], [0.025, 0.975]
            )
        j = cols.index("value")
        record["value_pct"] = 100 * avg[j] / avg[0]
        record["value_pct_low"], record["value_pct_high"] = np.quantile(
            100 * draws[:, j] / draws[:, 0], [0.025, 0.975]
        )
        result.append(record)
    pd.DataFrame(result).to_csv(dest / "diagnostic.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    run(a.out, a.smoke)
