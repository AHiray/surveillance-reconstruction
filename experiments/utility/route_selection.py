"""Chronological prediction of signed route advantage with a fixed ridge penalty."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from controlled import read, interval
from features import MISSING, SIGNAL, INTER

PRIMARY = ["regular", "random", "block"]
VARIABLES = MISSING + SIGNAL + INTER
METHODS = [
    "A",
    "B",
    "equal",
    "history",
    "missing",
    "signal",
    "additive",
    "adaptive",
    "native_train",
    "one_mask",
    "paired_train",
    "oracle",
]


def matched_sets(train, seed=5803):
    rng = np.random.default_rng(seed)
    groups = [[], [], []]
    for stream, g in train.groupby("stream"):
        dates = rng.permutation(g.origin.unique())
        dates = dates[: 2 * (len(dates) // 2)]
        for j, date in enumerate(dates):
            common = g[(g.origin == date) & (g.rep == 0)]
            groups[0].append(common[common.condition == "native"])
            groups[1].append(
                common[common.condition == ("block" if j % 2 else "random")]
            )
            if j < len(dates) // 2:
                groups[2].append(common[common.condition.isin(["block", "random"])])
    a, b, c = [pd.concat(p) for p in groups]
    assert len(a) == len(b) == len(c)
    assert (
        b.groupby(["stream", "condition"])
        .size()
        .equals(c.groupby(["stream", "condition"]).size())
    )
    return a, b, c


def fit(data, features, balanced):
    # Equal streams; in the full design average repetitions within origin/condition.
    if balanced:
        weights = 1 / data.groupby(["stream", "origin", "condition"]).rep.transform(
            "size"
        )
        weights /= weights.groupby(data.stream).transform("sum")
    else:
        weights = 1 / data.groupby("stream").rep.transform("size")
    w = weights / weights.mean()
    scaler = StandardScaler().fit(data[features], sample_weight=w)
    model = Ridge(alpha=10).fit(
        scaler.transform(data[features]), data.delta, sample_weight=w
    )
    return lambda x: model.predict(scaler.transform(x[features])), model.coef_


def scores(d, choice, name):
    truth = d.label
    if name == "equal":
        mae, mse, alert = d.equal, d.equal_mse, d.equal_alert
    else:
        mae = np.where(choice, d.B, d.A)
        mse = np.where(choice, d.B_mse, d.A_mse)
        alert = np.where(choice, d.B_alert, d.A_alert)
    valid = truth.notna()
    return pd.DataFrame(
        dict(
            mae=mae,
            mse=mse,
            tp=np.where(valid, (truth == 1) & (alert == 1), np.nan),
            fp=np.where(valid, (truth == 0) & (alert == 1), np.nan),
            fn=np.where(valid, (truth == 1) & (alert == 0), np.nan),
            label=valid.astype(float),
            choose_B=choice,
            method=name,
        ),
        index=d.index,
    )


def run(folder, out):
    out.mkdir(parents=True, exist_ok=False)
    df = read(folder)
    tables = []
    coefs = []
    choices = []
    sizes = []
    for seed, g in df.groupby("seed"):
        train = g[g.role == "selector_train"]
        test = g[
            (g.role != "selector_train") & g.condition.isin(PRIMARY + ["near", "far"])
        ].copy()
        full = train[train.condition.isin(PRIMARY)]
        native, one, paired = matched_sets(train)
        specs = [
            ("missing", MISSING, full),
            ("signal", SIGNAL, full),
            ("additive", MISSING + SIGNAL, full),
            ("adaptive", VARIABLES, full),
            ("native_train", VARIABLES, native),
            ("one_mask", VARIABLES, one),
            ("paired_train", VARIABLES, paired),
        ]
        decisions = {
            "A": False,
            "B": True,
            "equal": np.nan,
            "oracle": test.delta > 0,
            "history": test.history_delta > 0,
        }
        predlog = test[
            [
                "role",
                "stream",
                "origin",
                "condition",
                "rep",
                "seed",
                "delta",
                "n_history",
            ]
        ].copy()
        for name, variables, training in specs:
            predict, coef = fit(
                training,
                variables,
                name not in ["native_train", "one_mask", "paired_train"],
            )
            predlog[name] = predict(test)
            decisions[name] = predlog[name] > 0
            sizes.append(
                dict(
                    seed=seed,
                    method=name,
                    samples=len(training),
                    distinct_origins=len(
                        training[["stream", "origin"]].drop_duplicates()
                    ),
                )
            )
            coefs += [
                dict(seed=seed, method=name, feature=v, standardized_x_coef=c)
                for v, c in zip(variables, coef)
            ]
        choices.append(predlog)
        keys = ["role", "condition", "stream", "origin"]
        for name in METHODS:
            sc = scores(test, decisions[name], name)
            window = (
                pd.concat([test[keys], sc], axis=1)
                .groupby(keys)
                .mean(numeric_only=True)
            )
            site = window.groupby(["role", "condition", "stream"]).mean().reset_index()
            # Primary composite uses equal sparse conditions. For alert confusion
            # rates take only eligible windows/streams in each condition.
            primary = (
                site[site.condition.isin(PRIMARY)]
                .groupby(["role", "stream"])
                .mean(numeric_only=True)
                .reset_index()
                .assign(condition="primary")
            )
            tables.append(pd.concat([site, primary]).assign(seed=seed, method=name))
    pd.concat(choices).to_csv(out / "predicted_delta.csv.gz", index=False)
    pd.DataFrame(coefs).to_csv(out / "coefficients.csv", index=False)
    pd.DataFrame(sizes).to_csv(out / "training_sizes.csv", index=False)
    sites = pd.concat(tables)
    sites.to_csv(out / "sites.csv", index=False)
    keys = ["role", "condition", "seed"]
    s = sites.groupby(keys + ["method"]).mean(numeric_only=True).reset_index()
    s["rmse"] = np.sqrt(s.mse)
    s["precision"] = s.tp / (s.tp + s.fp)
    s["recall"] = s.tp / (s.tp + s.fn)
    s["f1"] = 2 * s.tp / (2 * s.tp + s.fp + s.fn)
    w = s.pivot(index=keys, columns="method", values="mae")
    best = w[["A", "B"]].min(axis=1)
    s = s.join(best.rename("best_fixed"), on=keys).join(
        w.oracle.rename("oracle_mae"), on=keys
    )
    s["gain"] = s.best_fixed - s.mae
    s["oracle_fraction"] = s.gain / (s.best_fixed - s.oracle_mae).replace(0, np.nan)
    s.to_csv(out / "metrics.csv", index=False)
    # Paired, descriptive site uncertainty, seeds averaged before resampling.
    effects = []
    for (role, condition), g in sites.groupby(["role", "condition"]):
        w = g.groupby(["stream", "method"]).mae.mean().unstack()
        ref = w[["A", "B"]].mean().idxmin()
        for m, b in [
            ("adaptive", ref),
            ("adaptive", "equal"),
            ("adaptive", "history"),
            ("adaptive", "missing"),
            ("adaptive", "additive"),
            ("paired_train", "one_mask"),
            ("paired_train", "native_train"),
        ]:
            mean, lo, hi = interval(w[m] - w[b])
            effects.append(
                dict(
                    role=role,
                    condition=condition,
                    method=m,
                    reference=b,
                    delta=mean,
                    lo=lo,
                    hi=hi,
                    sites=len(w),
                )
            )
    pd.DataFrame(effects).to_csv(out / "effects.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.folder, a.out)
