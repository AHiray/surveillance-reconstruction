"""Oracle potential on the archived matched-count forecast panel."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROUTES = HERE.parent / "routes"
KEY = ["protocol", "split", "seed", "stream", "origin", "condition"]


def vector(s):
    return np.array(json.loads(s), dtype=float)


def metrics(y, a, b):
    ea = np.nanmean(abs(y - a))
    eb = np.nanmean(abs(y - b))
    out = {
        "delta": ea - eb,
        "a_win": float(ea < eb),
        "b_win": float(eb < ea),
        "tie": float(ea == eb),
    }
    for name, z in [
        ("A", a),
        ("B", b),
        ("equal", (a + b) / 2),
        ("oracle", a if ea <= eb else b),
    ]:
        out[name] = np.nanmean(abs(y - z))
        out[name + "_mse"] = np.nanmean((y - z) ** 2)
    return out


def summarize(df):
    keys = ["protocol", "split", "seed", "condition"]
    nums = ["A", "B", "equal", "oracle", "a_win", "b_win", "tie"] + [
        n + "_mse" for n in ["A", "B", "equal", "oracle"]
    ]
    macro = df.groupby(keys + ["stream"])[nums].mean().groupby(keys).mean()
    for n in ["A", "B", "equal", "oracle"]:
        macro[n + "_rmse"] = np.sqrt(macro.pop(n + "_mse"))
    macro["oracle_gain"] = macro[["A", "B"]].min(axis=1) - macro.oracle
    macro["gain_percent"] = 100 * macro.oracle_gain / macro[["A", "B"]].min(axis=1)
    for q in [0.1, 0.25, 0.5, 0.75, 0.9]:
        macro[f"delta_q{q}"] = df.groupby(keys).delta.quantile(q)
    macro["windows"] = df.groupby(keys).size()
    return macro


def run(dest):
    dest.mkdir(parents=True, exist_ok=False)
    old = pd.read_csv(ROUTES / "controls/origins.csv.gz").query(
        "protocol in ['tycho','cdc_matched'] and condition!='native' and method in ['time_gru','grid_gru']"
    )
    w = (
        old.pivot(index=KEY + ["targets"], columns="method", values="prediction")
        .reset_index()
        .rename(columns={"grid_gru": "A_prediction", "time_gru": "B_prediction"})
    )
    later = pd.read_csv(
        ROUTES / "final/evaluation/new_tycho_predictions.csv.gz"
    ).assign(split="1956-57")
    w = pd.concat([w, later])[KEY + ["targets", "A_prediction", "B_prediction"]]
    assert not w.duplicated(KEY).any()
    result = pd.DataFrame(
        [
            metrics(vector(r.targets), vector(r.A_prediction), vector(r.B_prediction))
            for r in w.itertuples()
        ]
    )
    data = pd.concat([w[KEY].reset_index(drop=True), result], axis=1)
    data.to_csv(dest / "window_oracle.csv.gz", index=False)
    s = summarize(data)
    s.to_csv(dest / "oracle.csv")
    print(
        s.groupby(["protocol", "split"])[
            ["A", "B", "equal", "oracle", "gain_percent"]
        ].mean()
    )


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]))
