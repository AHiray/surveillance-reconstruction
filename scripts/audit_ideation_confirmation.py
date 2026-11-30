"""Describe the fixed new-site data after method lock, without changing it."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from wastewater_fgr import forecasting as fc


def main():
    out = ROOT / "results" / "ideation"
    lock = json.loads((out / "method_lock.json").read_text())
    path = ROOT / "data" / "ideation_confirmation" / "processed" / "cdc_observations.csv"
    frame = pd.read_csv(path)
    frame["day"] = frame.date.map(fc.day)
    if set(frame.stream_id) != set(lock["confirmation"]["cohort_ids"]):
        raise ValueError("Confirmation cohort differs from the fixed cohort")
    rows = []
    for stream, group in frame.groupby("stream_id"):
        group = group.sort_values("day")
        days = group.day.to_numpy(int)
        test = days >= fc.day(lock["confirmation"]["test_start"])
        gaps = np.diff(days[test])
        row = dict(stream_id=stream, reports=int(test.sum()),
                   exact=int(group.loc[test, "label_exact"].sum()),
                   median_test_gap_days=float(np.median(gaps)) if len(gaps) else None,
                   fraction_gaps_over7=float(np.mean(gaps > 7)) if len(gaps) else None)
        for scenario in ("weekly", "outage"):
            row[f"{scenario}_retained_fraction"] = float(np.mean([
                fc.observation_mask(days, scenario, seed, stream)[test].mean() for seed in (0, 1, 2)]))
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "confirmation_cadence.csv", index=False)
    test = frame.date >= lock["confirmation"]["test_start"]
    summary = dict(rows=len(frame), sites=int(frame.stream_id.nunique()),
                   exact=int(frame.label_exact.sum()), censored=int(frame.label_exact.eq(0).sum()),
                   test_reports=int(test.sum()), test_exact=int(frame.loc[test, "label_exact"].sum()),
                   first=frame.date.min(), last=frame.date.max(),
                   data_sha256=fc.digest(path), code_sha256=fc.digest(Path(__file__)),
                   method_lock_sha256=fc.digest(out / "method_lock.json"))
    (out / "confirmation_data_audit.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
