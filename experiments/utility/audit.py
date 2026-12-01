"""Verify archive reuse and design boundaries; summarize expanded oracle and stability."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from oracle import summarize
from controlled import read


def audit(root, out):
    out.mkdir(parents=True, exist_ok=False)
    archived = pd.read_csv(root / "archive_oracle/window_oracle.csv.gz")
    ranks = []
    checks = []
    support = []
    for d in ["tycho", "cdc_matched"]:
        f = read(root / "panels" / d)
        keys = ["stream", "origin", "condition", "rep", "seed"]
        assert not f.duplicated(keys).any()
        assert f.groupby(["stream", "origin"]).role.nunique().eq(1).all()
        assert f.oracle.le(f[["A", "B"]].min(axis=1) + 1e-9).all()
        assert (
            f[f.condition != "native"]
            .groupby(["stream", "origin"])
            .retained.nunique()
            .eq(1)
            .all()
        )
        selected = f[f.condition.isin(["regular", "random", "block"]) & f.rep.eq(0)]
        pairs = selected.merge(
            archived[archived.protocol == d],
            on=["stream", "origin", "seed", "condition"],
            suffixes=["", "_archive"],
        )
        for m in ["A", "B", "equal", "oracle"]:
            np.testing.assert_allclose(
                pairs[m], pairs[m + "_archive"], rtol=1e-6, atol=1e-5
            )
        checks.append(
            dict(domain=d, model_seed_rows=len(f), archive_matched_rows=len(pairs))
        )
        f["protocol"] = d
        f["split"] = f.role
        t = summarize(f)
        t = t.rename(columns={"windows": "mask_windows"})
        counts = f.groupby(["protocol", "split", "seed", "condition"]).origin.size()
        t["unique_origins"] = (
            f.drop_duplicates(
                ["protocol", "split", "seed", "condition", "stream", "origin"]
            )
            .groupby(["protocol", "split", "seed", "condition"])
            .size()
        )
        t.to_csv(out / (d + "_oracle.csv"))
        for role, g in f[f.condition.isin(["regular", "random", "block"])].groupby(
            "role"
        ):
            pivot = g.pivot(
                index=["condition", "stream", "origin", "rep"],
                columns="seed",
                values="delta",
            )
            agree = (
                (np.sign(pivot).nunique(axis=1) == 1)
                .groupby(["condition", "stream", "origin"])
                .mean()
                .groupby(["condition", "stream"])
                .mean()
                .groupby("condition")
                .mean()
                .mean()
            )
            ranks.append(dict(domain=d, role=role, seed_winner_agreement=agree))
            for seed, z in g.groupby("seed"):
                votes = (
                    z.groupby(["condition", "stream", "origin"])[
                        ["a_win", "b_win", "tie"]
                    ]
                    .mean()
                    .groupby(["condition", "stream"])
                    .mean()
                    .groupby("condition")
                    .mean()
                    .mean()
                )
                support.append(dict(domain=d, role=role, seed=seed, **votes.to_dict()))
    pd.DataFrame(checks).to_csv(out / "archive_check.csv", index=False)
    pd.DataFrame(ranks).to_csv(out / "agreement.csv", index=False)
    pd.DataFrame(support).to_csv(out / "window_winners.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    audit(a.root, a.out)
