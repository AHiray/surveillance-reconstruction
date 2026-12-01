"""Create a separate, preselected CDC site replay snapshot."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import acquire_cdc as cdc
from acquire_ideation_confirmation import FIXED_IDS


def acquire(dest):
    dest.mkdir(parents=True, exist_ok=False)
    groups = json.loads(
        (ROOT / "data/raw/cdc/training_stream_summaries.json").read_text()
    )
    eligible, original = cdc.select_streams(groups)
    excluded = {s["site"] for s in original} | {sid.split("_")[1] for sid in FIXED_IDS}
    selected = []
    for s in sorted(
        eligible,
        key=lambda r: (-int(r["days"]), int(r["site"]), json.dumps(r, sort_keys=True)),
    ):
        if s["site"] in excluded:
            continue
        excluded.add(s["site"])
        sig = {k: s[k] for k in cdc.GROUP_KEYS}
        tag = hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:8]
        selected.append(dict(s, stream_id=f"cdc_{s['site']}_{tag}"))
    lock = dest / "selection.json"
    if lock.exists() and json.loads(lock.read_text()) != selected:
        raise ValueError("New-site selection changed")
    lock.write_text(json.dumps(selected, indent=2))
    obs = []
    audits = []
    fetch = cdc.Acquisition()
    for s in selected:
        where = " AND ".join(k + " = " + cdc.sql_literal(s[k]) for k in cdc.GROUP_KEYS)
        where += " AND sample_location = 'wwtp' AND sample_collect_date <= '2026-10-27'"
        q = {
            "$select": ",".join(cdc.DOWNLOAD_COLUMNS),
            "$where": where,
            "$order": "sample_collect_date,record_id",
            "$limit": 10000,
        }
        raw = json.loads(
            fetch.get(cdc.api_url(q), dest / "raw" / (s["stream_id"] + ".json"))
        )
        if len(raw) >= 10000:
            raise ValueError("Truncated site")
        rows, audit = cdc.clean_stream(raw, s)
        obs.extend(rows)
        audits.append(dict(stream=s["stream_id"], **audit))
    output = dest / "observations.csv.gz"
    pd.DataFrame(obs)[["stream_id", "date", "y", "label_exact"]].to_csv(
        output, index=False, compression={"method": "gzip", "mtime": 0}
    )
    pd.DataFrame(audits).to_csv(dest / "audit.csv", index=False)
    (dest / "manifest.json").write_text(
        json.dumps(dict(sha256=cdc.sha256(output), requests=fetch.requests), indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    acquire(p.parse_args().dest.resolve())
