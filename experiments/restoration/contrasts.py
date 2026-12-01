"""Location contrasts pair all three interventions on the same original window."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def bounds(series):
    values = series.dropna().to_numpy()
    rng = np.random.default_rng(731)
    draws = rng.choice(values, (5000, len(values)), replace=True).mean(axis=1)
    return dict(states=len(values), mean=values.mean(), lo=np.quantile(draws, .025),
                hi=np.quantile(draws, .975))


def run(folder):
    df = pd.read_csv(folder / "predictions.csv.gz")
    key = ["mode","split","location","stream","origin","seed"]
    forecasts = df.pivot(index=key, columns="arm", values="prediction")
    shifts = (forecasts.restored - forecasts.none).abs()
    shifts.groupby(["mode","split","location","stream"]).mean().groupby(
        ["mode","split","location"]).mean().rename("mean_absolute_prediction_shift").to_csv(folder / "shift.csv")
    errors = df.pivot(index=key, columns="arm", values="error")
    value = errors.none - errors.restored
    locations = value.unstack("location")
    groups = df[df.arm=="linear"].set_index(key).band
    output = []
    for (mode, split), panel in locations.groupby(["mode","split"]):
        for first, second in [("trailing","older_inside"),("recent_inside","older_inside"),("trailing","recent_inside")]:
            paired = (panel[first]-panel[second]).groupby("stream").mean()
            output.append(dict(mode=mode,split=split,contrast=f"{first} minus {second}",**bounds(paired)))
    by_band = value.groupby([*key[:4],groups]).mean().unstack("band")
    for (mode,split,location), g in by_band.groupby(key[:3]):
        if location!="trailing":
            output.append(dict(mode=mode,split=split,contrast=f"{location}: apart minus close",
                               **bounds(g.apart-g.close)))
    pd.DataFrame(output).to_csv(folder / "contrasts.csv", index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    run(p.parse_args().folder)
