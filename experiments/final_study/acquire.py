"""Build a site-disjoint application snapshot; eligibility uses archived metadata only."""

import hashlib
import json
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import acquire_cdc as cdc
from acquire_ideation_confirmation import FIXED_IDS


def selection():
    groups = json.loads(
        (ROOT / "data/raw/cdc/training_stream_summaries.json").read_text()
    )
    _, orig = cdc.select_streams(groups)
    extra = json.loads(
        (ROOT / "experiments/routes/new_sites/selection.json").read_text()
    )
    used = {s["site"] for s in orig + extra} | {s.split("_")[1] for s in FIXED_IDS}
    selected = []
    for g in sorted(
        groups,
        key=lambda s: (-int(s["days"]), int(s["site"]), json.dumps(s, sort_keys=True)),
    ):
        if g["site"] in used or not all(g.get(k) for k in cdc.GROUP_KEYS):
            continue
        if (
            int(g["days"]) < 60
            or (pd.Timestamp(g["last"]) - pd.Timestamp(g["first"])).days < 180
            or g["last"] < "2023-12-01"
        ):
            continue
        sig = {k: g[k] for k in cdc.GROUP_KEYS}
        tag = hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:8]
        selected.append(dict(g, stream_id=f"cdc_{g['site']}_{tag}"))
        used.add(g["site"])
        if len(selected) == 12:
            break
    return selected


def main(dest):
    dest.mkdir(parents=True, exist_ok=True)
    lock = dest / "selection.json"
    chosen = selection()
    if lock.exists():
        assert json.loads(lock.read_text()) == chosen
    else:
        lock.write_text(json.dumps(chosen, indent=2))
    fetch = cdc.Acquisition()
    rows = []
    audit = []
    for s in chosen:
        where = " AND ".join(k + " = " + cdc.sql_literal(s[k]) for k in cdc.GROUP_KEYS)
        where += " AND sample_location = 'wwtp' AND sample_collect_date >= '2023-11-07' AND sample_collect_date <= '2026-10-27'"
        url = cdc.api_url(
            {
                "$select": ",".join(cdc.DOWNLOAD_COLUMNS),
                "$where": where,
                "$order": "sample_collect_date,record_id",
                "$limit": 10000,
            }
        )
        records = json.loads(fetch.get(url, dest / "raw" / (s["stream_id"] + ".json")))
        if len(records) >= 10000:
            raise ValueError("truncated snapshot")
        cleaned, counts = cdc.clean_stream(records, s)
        rows.extend(cleaned)
        audit.append(dict(stream=s["stream_id"], **counts))
    out = dest / "observations.csv.gz"
    pd.DataFrame(rows, columns=["stream_id", "date", "y", "label_exact"]).to_csv(
        out, index=False, compression={"method": "gzip", "mtime": 0}
    )
    pd.DataFrame(audit).to_csv(dest / "cleaning.csv", index=False)
    (dest / "manifest.json").write_text(
        json.dumps(dict(sha256=cdc.sha256(out), requests=fetch.requests), indent=2)
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
