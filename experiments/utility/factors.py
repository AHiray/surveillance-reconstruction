import argparse
import sys
from pathlib import Path
import pandas as pd
from features import features, MISSING, SIGNAL, INTER
from oracle import HERE, ROUTES

sys.path.insert(0, str(ROUTES))
from controls import load


def run(dest, archive_dir):
    dest.mkdir(parents=True, exist_ok=False)
    scores = pd.read_csv(archive_dir / "window_oracle.csv.gz")
    records = []
    for domain in ["tycho", "cdc_matched"]:
        rows = load(domain, end="1957-12-31" if domain == "tycho" else None)
        for r in rows:
            if r["condition"] == "native" or r["split"] == "train":
                continue
            records.append(
                dict(
                    protocol=domain,
                    **{k: r[k] for k in ["stream", "origin", "condition"]},
                    **features(r["x"], domain)
                )
            )
    keys = ["protocol", "stream", "origin", "condition"]
    data = scores.merge(pd.DataFrame(records), on=keys, validate="many_to_one")
    assert len(data) == len(scores)
    result = []
    for keys, g in data.groupby(["protocol", "split", "seed"]):
        # Rank within series and condition to remove between-site level differences.
        ranks = g.groupby(["stream", "condition"])[
            MISSING + SIGNAL + INTER + ["delta"]
        ].rank(pct=True)
        ranks -= ranks.groupby([g.stream, g.condition]).transform("mean")
        for var in MISSING + SIGNAL + INTER:
            result.append(
                dict(
                    protocol=keys[0],
                    split=keys[1],
                    seed=keys[2],
                    feature=var,
                    within_rank_r=ranks[var].corr(ranks.delta),
                )
            )
    pd.DataFrame(result).to_csv(dest / "associations.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--archive-dir", type=Path, default=HERE / "archive_oracle")
    a = p.parse_args()
    run(a.dest, a.archive_dir)
