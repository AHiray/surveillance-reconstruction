"""Rebuild state-equal MAE/RMSE from matched point predictions, using the standard library."""

import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


def main():
    path = Path(__file__).with_name("predictions.csv.gz")
    methods = "mean linear pchip kalman gp moment process".split()
    scores = defaultdict(list)
    with gzip.open(path, "rt") as f:
        for row in csv.DictReader(f):
            for subset in ["all", "long"] if int(row["gap"]) >= 8 else ["all"]:
                for m in methods:
                    scores[row["split"], subset, m, row["series"]].append(
                        float(row[m]) - float(row["truth"])
                    )
    print("period   subset   method          MAE     RMSE")
    for y, s in sorted({k[:2] for k in scores}):
        for m in methods:
            g = [x for k, x in scores.items() if k[:3] == (y, s, m)]
            print(
                f"{y:8} {s:7} {m:10} {mean(mean(map(abs,x)) for x in g):8.2f} {mean(math.sqrt(mean(a*a for a in x)) for x in g):8.2f}"
            )


if __name__ == "__main__":
    main()
