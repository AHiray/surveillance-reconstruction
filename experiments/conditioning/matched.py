"""Post-hoc CDC composition check on continuing sites and long internal gaps."""

import sys
from pathlib import Path
import pandas as pd

folder = Path(sys.argv[1])
d = pd.read_csv(folder / "cdc_external.csv.gz")
matched = set(d.query("split=='2024_additional'").series) & set(
    d.query("split=='2025_additional'").series
)
rows = []
for split, g in d[d.series.isin(matched) & (d.gap >= 8)].groupby("split"):
    for s, p in g.groupby("series"):
        rows.append(
            dict(
                split=split,
                series=s,
                points=len(p),
                delta=(
                    (p.adaptive - p.truth).abs() - (p.corrected - p.truth).abs()
                ).mean(),
            )
        )
pd.DataFrame(rows).to_csv(folder / "cdc_matched.csv", index=False)
