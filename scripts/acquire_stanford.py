#!/usr/bin/env python3
"""Acquire Chan et al.'s published daily San Jose dataset (CC BY 4.0).

This uses the separately licensed Stanford Digital Repository deposit, not the
live WastewaterSCAN dashboard. No author contact or external message is sent.
"""
import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
import xml.etree.ElementTree as ET

from acquire_cdc import ROOT, Acquisition, dump, sha256, write_csv

DRUID = "yg713sw8276"
DATA_FILE = "SanJose_20201115-20220915.csv"
TRAIN_END = "2021-11-15"
TEST_START = "2022-05-15"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    acquisition = Acquisition(args.refresh)
    raw_dir = ROOT / "data/raw/stanford"
    metadata_bytes = acquisition.get(f"https://purl.stanford.edu/{DRUID}.xml", raw_dir / "metadata.xml")
    metadata = ET.fromstring(metadata_bytes)
    license_url = metadata.findtext("./rightsMetadata/use/license")
    if license_url != "https://creativecommons.org/licenses/by/4.0/legalcode":
        raise RuntimeError("Published repository license changed; inspect before using")
    files = {file.get("id"): file for file in metadata.findall("./contentMetadata/resource/file")}
    contents = {}
    for name in ["README.txt", DATA_FILE]:
        payload = acquisition.get(f"https://stacks.stanford.edu/file/{DRUID}/{name}", raw_dir / name, limit=1024 * 1024)
        expected = files[name].findtext("checksum[@type='md5']")
        if hashlib.md5(payload).hexdigest() != expected:
            raise RuntimeError(f"Repository checksum mismatch for {name}")
        contents[name] = payload.decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(contents[DATA_FILE])))
    output, dates = [], set()
    for row in rows:
        date = dt.datetime.strptime(row["Date"], "%m/%d/%Y").date().isoformat()
        if date in dates:
            raise RuntimeError("Duplicate daily date in published dataset")
        dates.add(date)
        ratio = float(row["N_PMMoV"])
        raw_concentration = float(row["N_Gene_gc_g_dry_weight"])
        if not (math.isfinite(ratio) and ratio > 0 and raw_concentration > 0):
            raise RuntimeError("Nonpositive or nonfinite concentration needs explicit handling")
        output.append({
            "stream_id": "stanford_san_jose_n_pmmov", "site": "San Jose", "state": "ca", "date": date,
            "concentration": ratio, "y": math.log10(ratio), "transform": "log10",
            "raw_concentration": raw_concentration, "raw_units": "gene copies/g dry solids",
            "raw_y": math.log10(1 + raw_concentration), "pmmov": float(row["PMMoV_gc_g_dry_weight"]),
            "is_censored": 0, "label_exact": 1, "censor_lower": ratio, "censor_upper": ratio,
            "lod": "", "n_samples": 1, "source": "Chan et al. 2023 published Stanford repository",
            "units": "N/PMMoV unitless ratio", "sample_matrix": "settled solids", "sample_type": "24-hour composite",
            "major_lab_method": "published protocol", "pcr_type": "digital RT-PCR", "gene_targets": "N",
            "split": "train" if date < TRAIN_END else ("validation" if date < TEST_START else "test"),
        })
    output.sort(key=lambda x: x["date"])
    start = dt.date.fromisoformat(output[0]["date"])
    end = dt.date.fromisoformat(output[-1]["date"])
    if len(output) != (end - start).days + 1:
        raise RuntimeError("Daily benchmark has missing days; revise masking assumptions")
    path = ROOT / "data/processed/stanford_observations.csv"
    write_csv(path, output)
    manifest_path = ROOT / "data/manifests/stanford_acquisition.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() and not args.refresh else None
    dump(manifest_path, {
        "repository_url": f"https://purl.stanford.edu/{DRUID}",
        "doi": "https://doi.org/10.25740/yg713sw8276",
        "paper": "https://doi.org/10.1371/journal.pwat.0000088",
        "citation": "Chan, E., Kennedy, L., Wolfe, M., and Boehm, A. (2022). Data and R code for trend and downsampling analysis of wastewater SARS-CoV-2 RNA paper. Stanford Digital Repository. doi:10.25740/yg713sw8276.",
        "license": license_url, "retrieved_date": "2026-10-31",
        "requests": previous["requests"] if previous and not acquisition.bytes else acquisition.requests,
        "output": {"path": str(path.relative_to(ROOT)), "sha256": sha256(path), "rows": len(output)},
        "split_rule": "First 12 calendar months train; following 6 calendar months validation; remainder test; frozen from date range before outcome analysis.",
        "train_end_exclusive": TRAIN_END, "test_start_inclusive": TEST_START,
        "split_counts": {split: sum(r["split"] == split for r in output) for split in ["train", "validation", "test"]},
        "first_date": output[0]["date"], "last_date": output[-1]["date"],
        "target": "log10(N/PMMoV) using published N_PMMoV ratio; this is NOT log10(1+ratio). The ratio is rounded in the source. Raw N gene copies/g dry solids and PMMoV also retained for sensitivity analysis.",
        "cautions": ["One dense site, not independent multisite replication.", "Different matrix and units from CDC raw wastewater; analyze separately, do not pool absolute MAE.", "Publication-era observations may overlap foundation-model pretraining; temporal zero-shot contamination cannot be ruled out without training-data audit."],
    })
    print(json.dumps({"rows": len(output), "first": output[0]["date"], "last": output[-1]["date"], "output": str(path)}))


if __name__ == "__main__":
    main()
