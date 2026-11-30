#!/usr/bin/env python3
"""Download a pinned, CC BY 4.0 Eawag table for exploratory domain analysis.

Does not modify the frozen CDC/Stanford study. Public GETs only, <=10 MiB.
"""
import csv
import io
import json
from acquire_cdc import ROOT, Acquisition, dump

REVISION = "c0202239d5d25d99aab3f8ccb677198965063350"
BASE = f"https://raw.githubusercontent.com/adrian-lison/EpiSewer-study/{REVISION}"
FILES = ["README.md", "data/ww_data/README.md", "data/ww_data/dPCR_time_series_until_2025-05-31.csv"]


def main():
    acquisition = Acquisition()
    for filename in FILES:
        name = "repository_README.md" if filename == "README.md" else filename.split("/")[-1]
        limit = 9*1024*1024 if filename.endswith(".csv") else 64*1024
        payload = acquisition.get(f"{BASE}/{filename}", ROOT / "data/raw/swiss" / name, limit=limit)
        if filename.endswith(".csv"):
            reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig")))
            fields = reader.fieldnames
            rows = sum(1 for _ in reader)
    manifest = ROOT / "data/manifests/swiss_acquisition.json"
    old = json.loads(manifest.read_text()) if manifest.exists() else None
    dump(manifest, {
        "purpose": "Exploratory domain audit after original study; not a new confirmatory test",
        "repository": "https://github.com/adrian-lison/EpiSewer-study",
        "revision": REVISION,
        "paper": "https://www.nature.com/articles/s41467-026-75380-3",
        "license": "CC BY 4.0 (paper Data availability statement for Eawag wastewater data)",
        "attribution": "Eawag wastewater surveillance data; Lison et al. (2026), Real-time estimation of pathogen transmission dynamics from wastewater, Nature Communications 17, 8563.",
        "requests": old["requests"] if old and not acquisition.bytes else acquisition.requests,
        "rows": rows, "columns": fields,
        "cautions": ["Published analysis snapshot, not historical release vintages.", "No inferential or predictive endpoint selected before looking at these data.", "Do not pool with CDC or Stanford targets without unit and assay reconciliation."],
    })
    print(json.dumps({"rows": rows, "columns": fields, "new_download_bytes": acquisition.bytes}))


if __name__ == "__main__":
    main()
