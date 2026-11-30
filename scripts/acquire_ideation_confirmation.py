#!/usr/bin/env python3
"""Acquire the locked ten-site CDC confirmation cohort into an isolated folder.

The default is a read-only, metadata-only plan. Downloading requires --download,
--lock PATH and the expected --lock-sha256 HASH. The lock JSON must contain
confirmation.cohort_ids and confirmation.snapshot_end. No refresh, replacement,
assay merging, model invocation or evaluation is performed here.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
from pathlib import Path
import shutil
import sys

sys.dont_write_bytecode = True
import acquire_cdc as cdc


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "ideation_confirmation"
METADATA = ROOT / "results" / "ideation" / "confirmation_metadata.json"
SNAPSHOT_END = "2026-10-27"
MAX_ROWS = 10000
MIN_FREE_BYTES = 256 * 1024 * 1024
FIXED_IDS = (
    "cdc_1738_0dbefc03", "cdc_1732_644e4bdf", "cdc_1735_2925e29d",
    "cdc_1747_31c5e495", "cdc_1757_95a0d9a0", "cdc_1731_d75e2949",
    "cdc_1722_cc1e724e", "cdc_1746_9fae44ef", "cdc_1733_660c1d74",
    "cdc_1728_7661c9d1",
)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def destination(relative):
    path = OUTPUT / relative
    if OUTPUT.resolve() != OUTPUT or not path.resolve().is_relative_to(OUTPUT):
        raise ValueError("Confirmation output paths must not escape the isolated folder")
    return path


def write_json(relative, value):
    path = destination(relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def selected_streams():
    metadata = json.loads(METADATA.read_text())
    if tuple(metadata["recommended_cohort"]["selected_ids"]) != FIXED_IDS:
        raise ValueError("Metadata cohort differs from the fixed ten confirmation streams")
    if cdc.sha256(ROOT / "data/raw/cdc/training_stream_summaries.json") != metadata["training_summary_sha256"]:
        raise ValueError("Original training metadata changed")
    if cdc.sha256(ROOT / "data/manifests/cdc_selection.json") != metadata["training_selection_manifest_sha256"]:
        raise ValueError("Original site selection changed")
    by_id = {row["stream_id"]: row for row in metadata["new_ordered_candidates"]}
    selected = [by_id[stream] for stream in FIXED_IDS]
    for row in selected:
        fingerprint = cdc.hashlib.sha256(json.dumps(
            {key: row[key] for key in cdc.GROUP_KEYS}, sort_keys=True).encode()).hexdigest()[:8]
        if row["stream_id"] != "cdc_" + row["site"] + "_" + fingerprint:
            raise ValueError("Assay descriptor fingerprint does not match stream ID")
        if row["state_territory"] != "or" or row["source"] != "State_Territory":
            raise ValueError("Unexpected state/source in confirmation cohort")
        if row["site"] in set(metadata["original_selected_sites"]):
            raise ValueError("Confirmation site overlaps the original acquired cohort")
    return selected


def stream_query(stream):
    where = " AND ".join(key + " = " + cdc.sql_literal(stream[key]) for key in cdc.GROUP_KEYS)
    where += " AND sample_location = 'wwtp' AND sample_collect_date <= '" + SNAPSHOT_END + "'"
    return {"$select": ",".join(cdc.DOWNLOAD_COLUMNS), "$where": where,
            "$order": "sample_collect_date,record_id", "$limit": MAX_ROWS}


def validate_raw(raw, stream):
    if not isinstance(raw, list) or len(raw) >= MAX_ROWS:
        raise ValueError("Unexpected or potentially truncated CDC stream response")
    for row in raw:
        if not isinstance(row, dict) or any(row.get(key) != stream[key] for key in cdc.GROUP_KEYS):
            raise ValueError("CDC response crosses an assay/site boundary")
        if row.get("sample_location") != "wwtp":
            raise ValueError("CDC response crosses the fixed sampling-location boundary")
        # The original cleaner handles malformed dates. Valid later dates are
        # rejected here because its own upper bound is four days more permissive.
        try:
            date = dt.date.fromisoformat(row.get("sample_collect_date", ""))
        except (ValueError, TypeError):
            continue
        if date.isoformat() > SNAPSHOT_END:
            raise ValueError("CDC response exceeds the frozen 2026-10-27 date bound")


def load_lock(path, expected_sha256):
    path = path.resolve()
    if not path.is_file() or cdc.sha256(path) != expected_sha256.lower():
        raise ValueError("Missing lock or lock SHA-256 does not match the supplied digest")
    lock = json.loads(path.read_text())
    confirmation = lock["confirmation"]
    if tuple(confirmation["cohort_ids"]) != FIXED_IDS:
        raise ValueError("Lock cohort differs from the fixed confirmation cohort")
    if confirmation["snapshot_end"] != SNAPSHOT_END:
        raise ValueError("Lock must freeze confirmation snapshot_end to 2026-10-27")
    if confirmation.get("metadata_sha256", cdc.sha256(METADATA)) != cdc.sha256(METADATA):
        raise ValueError("Lock metadata SHA-256 does not match the cohort audit")
    return {"path": str(path), "sha256": cdc.sha256(path), "contents": lock}


def acquire(selected, lock):
    signature = {"lock_sha256": lock["sha256"], "metadata_sha256": cdc.sha256(METADATA),
                 "acquisition_script_sha256": cdc.sha256(Path(__file__)),
                 "original_acquisition_script_sha256": cdc.sha256(Path(cdc.__file__)),
                 "cohort_ids": list(FIXED_IDS), "snapshot_end": SNAPSHOT_END}
    manifest_path = destination("manifest.json")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("signature") != signature:
            raise ValueError("Existing confirmation snapshot belongs to a different lock/code; no overwrite allowed")
    else:
        manifest = {"schema": 1, "status": "started", "started_at_utc": now(),
                    "signature": signature, "lock": lock, "selected": selected,
                    "dataset": cdc.DATASET, "requests": [],
                    "train_end_exclusive": cdc.TRAIN_END, "test_start": cdc.TEST_START,
                    "storage_budget_bytes": cdc.MAX_BYTES,
                    "selection": "Fixed metadata-selected ten Oregon sites; no replacement after outcomes",
                    "cleaning": "Reuse acquire_cdc.clean_stream unchanged; validate exact assay descriptors and the stricter snapshot end before cleaning",
                    "availability_note": "Retrospective collection-date snapshot; date_updated is not a historical publication timestamp"}
    previous = {Path(row["path"]).name: row for row in manifest["requests"]}
    if not set(previous).issubset({stream + ".json" for stream in FIXED_IDS}):
        raise ValueError("Manifest contains a stream outside the fixed cohort")
    for name, request in previous.items():
        path = destination("raw/" + name)
        if not path.exists() or cdc.sha256(path) != request["sha256"]:
            raise ValueError("Previously acquired raw snapshot is missing or modified; no re-download allowed")
    for path in destination("raw").glob("*.json"):
        if path.name not in previous or cdc.sha256(path) != previous[path.name]["sha256"]:
            raise ValueError("Untracked or modified raw confirmation file; refusing silent reuse/replacement")
    if manifest.get("status") == "complete":
        for row in manifest["requests"]:
            path = destination("raw/" + Path(row["path"]).name)
            if not path.exists() or cdc.sha256(path) != row["sha256"]:
                raise ValueError("Completed raw snapshot is missing or modified")
        output = destination("processed/cdc_observations.csv")
        if not output.exists() or cdc.sha256(output) != manifest["output"]["sha256"]:
            raise ValueError("Completed processed snapshot is missing or modified")
        return manifest
    if shutil.disk_usage(ROOT).free < MIN_FREE_BYTES:
        raise RuntimeError("At least 256 MiB free space is required before acquisition")
    acquisition = cdc.Acquisition(refresh=False)
    all_rows, audits, payload_bytes = [], [], 0
    write_json("manifest.json", manifest)
    try:
        for stream in selected:
            path = destination("raw/" + stream["stream_id"] + ".json")
            url = cdc.api_url(stream_query(stream))
            if path.name in previous and previous[path.name]["url"] != url:
                raise ValueError("Cached raw file was retrieved using a different query")
            payload = acquisition.get(url, path, limit=min(4 * 1024 * 1024, cdc.MAX_BYTES - payload_bytes))
            payload_bytes += len(payload)
            if payload_bytes > cdc.MAX_BYTES:
                raise RuntimeError("Cached plus downloaded source data exceeds 20 MiB")
            request = previous.get(path.name, acquisition.requests[-1])
            if path.name not in previous:
                manifest["requests"].append(request)
                previous[path.name] = request
                write_json("manifest.json", manifest)
            raw = json.loads(payload)
            validate_raw(raw, stream)
            rows, audit = cdc.clean_stream(raw, stream)
            all_rows.extend(rows)
            audits.append({"stream_id": stream["stream_id"], "site": stream["site"], **audit})
            manifest["cleaning_audit"] = audits
            write_json("manifest.json", manifest)
            print(f"Acquired {len(audits)}/{len(selected)} fixed streams", flush=True)
        if not all_rows:
            raise RuntimeError("No cleaned observations; record attrition, do not replace sites")
        output = destination("processed/cdc_observations.csv")
        temporary = output.with_suffix(".csv.tmp")
        cdc.write_csv(temporary, all_rows)
        temporary.replace(output)
        manifest.update(status="complete", completed_at_utc=now(), cleaning_audit=audits,
                        cleaning_totals=dict(sum((collections.Counter({key: value for key, value in audit.items()
                            if isinstance(value, int)}) for audit in audits), collections.Counter())),
                        snapshot_payload_bytes=payload_bytes,
                        snapshot_network_bytes=sum(row["bytes"] for row in manifest["requests"]),
                        output={"path": str(output.relative_to(ROOT)), "sha256": cdc.sha256(output),
                                "rows": len(all_rows), "selected_sites": len(selected)})
        manifest.pop("error", None)
        write_json("manifest.json", manifest)
        return manifest
    except Exception as exc:
        manifest.update(status="failed", failed_at_utc=now(), error=str(exc))
        write_json("manifest.json", manifest)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Execute the locked concentration acquisition")
    parser.add_argument("--lock", type=Path, help="Frozen method/evaluation lock JSON")
    parser.add_argument("--lock-sha256", help="Expected SHA-256 of that frozen lock")
    args = parser.parse_args()
    selected = selected_streams()
    if not args.download:
        print(json.dumps({"mode": "metadata_only_dry_run", "network_requests": 0,
                          "writes": 0, "cohort_ids": list(FIXED_IDS), "snapshot_end": SNAPSHOT_END,
                          "destination": str(OUTPUT), "storage_budget_bytes": cdc.MAX_BYTES,
                          "required_lock_fields": ["confirmation.cohort_ids", "confirmation.snapshot_end"]}, indent=2))
        return
    if args.lock is None or not args.lock_sha256:
        parser.error("--download requires --lock and --lock-sha256; freeze the method before opening outcomes")
    lock = load_lock(args.lock, args.lock_sha256)
    manifest = acquire(selected, lock)
    print(json.dumps({"status": manifest["status"], "manifest": str(destination("manifest.json")),
                      "selected_sites": len(FIXED_IDS), "payload_bytes": manifest["snapshot_payload_bytes"]}))


if __name__ == "__main__":
    main()
