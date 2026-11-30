#!/usr/bin/env python3
"""Bounded, reproducible CDC wastewater acquisition using training-only selection.

Standard library only. Network calls are public, read-only GET requests. A cached
snapshot is reused unless --refresh is supplied. No WastewaterSCAN rows are used.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import statistics
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://data.cdc.gov"
DATASET = "j9g8-acpt"
TRAIN_END = "2024-01-01"
TEST_START = "2025-01-01"
SNAPSHOT_MAX_DATE = "2026-10-31"
GROUP_KEYS = ["site", "state_territory", "source", "sample_matrix", "sample_type",
              "major_lab_method", "pcr_type", "pcr_gene_target_agg", "pcr_target_units"]
DOWNLOAD_COLUMNS = GROUP_KEYS + ["record_id", "sample_id", "sample_collect_date", "sample_location",
    "pcr_target_avg_conc", "pcr_target_avg_conc_lin", "lod_sewage", "pcr_target_detect",
    "ntc_amplify", "inhibition_detect", "inhibition_adjust", "date_updated"]
BASE_WHERE = ("source = 'State_Territory' AND sample_location = 'wwtp' "
              "AND sample_matrix = 'raw wastewater' "
              "AND pcr_target_units = 'copies/l wastewater'")
MAX_BYTES = 20 * 1024 * 1024


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sql_literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def api_url(query):
    return BASE + "/resource/" + DATASET + ".json?" + urllib.parse.urlencode(query)


class Acquisition:
    def __init__(self, refresh=False):
        self.refresh = refresh
        self.requests = []
        self.bytes = 0

    def get(self, url, path, limit=4 * 1024 * 1024):
        if path.exists() and not self.refresh:
            payload = path.read_bytes()
            retrieved = "cached; see original acquisition manifest"
        else:
            for attempt in range(3):
                try:
                    request = urllib.request.Request(url, headers={"User-Agent": "WastewaterResearch/1.0"})
                    with urllib.request.urlopen(request, timeout=60) as response:
                        payload = response.read(limit + 1)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(1 + attempt)
            if len(payload) > limit:
                raise RuntimeError(f"Response exceeds {limit} byte limit: {url}")
            retrieved = dt.datetime.now(dt.timezone.utc).isoformat()
            self.bytes += len(payload)
            if self.bytes > MAX_BYTES:
                raise RuntimeError("Acquisition exceeds 20 MiB network budget")
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(path.suffix + ".tmp")
            temp.write_bytes(payload)
            temp.replace(path)
        self.requests.append({"url": url, "path": str(path.relative_to(ROOT)),
                              "retrieved_utc": retrieved, "bytes": len(payload),
                              "sha256": hashlib.sha256(payload).hexdigest()})
        return payload

    def json(self, query, name):
        path = ROOT / "data/raw/cdc" / name
        return json.loads(self.get(api_url(query), path))


def select_streams(groups, n=30):
    eligible = []
    for row in groups:
        if not all(row.get(k) for k in GROUP_KEYS):
            continue
        span = (dt.date.fromisoformat(row["last"]) - dt.date.fromisoformat(row["first"])).days
        if int(row["days"]) >= 200 and span >= 730 and row["last"] >= "2023-12-01":
            eligible.append(dict(row, training_span_days=span))
    by_state = collections.defaultdict(list)
    for row in sorted(eligible, key=lambda x: (-int(x["days"]), int(x["site"]), json.dumps(x, sort_keys=True))):
        by_state[row["state_territory"]].append(row)
    selected, seen = [], set()
    while len(selected) < n and any(by_state.values()):
        for state in sorted(by_state):
            while by_state[state] and by_state[state][0]["site"] in seen:
                by_state[state].pop(0)
            if by_state[state] and len(selected) < n:
                row = by_state[state].pop(0)
                seen.add(row["site"])
                fingerprint = hashlib.sha256(json.dumps({k: row[k] for k in GROUP_KEYS}, sort_keys=True).encode()).hexdigest()[:8]
                row["stream_id"] = "cdc_" + row["site"] + "_" + fingerprint
                selected.append(row)
    if len(selected) != n:
        raise RuntimeError(f"Only {len(selected)} eligible distinct sites; expected {n}")
    return eligible, selected


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def clean_stream(raw, stream):
    audit = collections.Counter()
    dates = collections.defaultdict(list)
    seen = set()
    for row in raw:
        audit["input_rows"] += 1
        if any(row.get(k) != stream[k] for k in GROUP_KEYS):
            raise ValueError("API returned a record outside the selected stream")
        record = row.get("record_id")
        if record in seen:
            audit["excluded_duplicate_record_id"] += 1
            continue
        seen.add(record)
        date = row.get("sample_collect_date", "")
        try:
            dt.date.fromisoformat(date)
        except ValueError:
            audit["excluded_invalid_date"] += 1
            continue
        if date > SNAPSHOT_MAX_DATE:
            audit["excluded_after_snapshot_date"] += 1
            continue
        if str(row.get("ntc_amplify", "")).lower() == "yes":
            audit["excluded_positive_negative_control"] += 1
            continue
        if row.get("inhibition_detect") == "yes" and row.get("inhibition_adjust") != "yes":
            audit["excluded_unadjusted_inhibition"] += 1
            continue
        raw_value = number(row.get("pcr_target_avg_conc"))
        lod = number(row.get("lod_sewage"))
        detect = str(row.get("pcr_target_detect", "")).lower()
        if raw_value is None or raw_value < 0:
            audit["excluded_missing_or_negative_concentration"] += 1
            continue
        censored = detect == "no" or raw_value == 0
        if censored:
            if lod is None or lod <= 0:
                audit["excluded_nondetect_without_positive_lod"] += 1
                continue
            value, lower, upper = lod / 2.0, 0.0, lod
            audit["retained_censored_lod_half_for_model"] += 1
            if raw_value > 0:
                audit["positive_raw_value_but_detect_no"] += 1
        else:
            value = lower = upper = raw_value
            audit["retained_detected"] += 1
            if detect != "yes":
                audit["positive_concentration_unknown_detect_flag"] += 1
        dates[date].append({"value": value, "raw": raw_value, "lod": lod,
                            "censored": censored, "lower": lower, "upper": upper,
                            "record_id": record, "sample_id": row.get("sample_id", "")})
    output = []
    for date, samples in sorted(dates.items()):
        value = statistics.median(x["value"] for x in samples)
        censored = any(x["censored"] for x in samples)
        output.append({
            "stream_id": stream["stream_id"], "site": stream["site"],
            "state": stream["state_territory"], "date": date,
            "concentration": value, "y": math.log10(1.0 + value),
            "raw_concentration": statistics.median(x["raw"] for x in samples),
            "is_censored": int(censored), "label_exact": int(not censored),
            "censor_lower": statistics.median(x["lower"] for x in samples),
            "censor_upper": statistics.median(x["upper"] for x in samples),
            "lod": statistics.median(x["lod"] for x in samples if x["lod"] is not None) if any(x["lod"] is not None for x in samples) else "",
            "n_samples": len(samples), "source": stream["source"],
            "units": stream["pcr_target_units"], "sample_matrix": stream["sample_matrix"],
            "sample_type": stream["sample_type"], "major_lab_method": stream["major_lab_method"],
            "pcr_type": stream["pcr_type"], "gene_targets": stream["pcr_gene_target_agg"],
            "split": "train" if date < TRAIN_END else ("validation" if date < TEST_START else "test"),
        })
        if len(samples) > 1:
            audit["date_groups_with_multiple_records"] += 1
            audit["rows_collapsed_by_within_stream_daily_median"] += len(samples) - 1
    audit["output_days"] = len(output)
    for split in ["train", "validation", "test"]:
        subset = [r for r in output if r["split"] == split]
        audit[split + "_days"] = len(subset)
        audit[split + "_censored_days"] = sum(r["is_censored"] for r in subset)
    return output, dict(audit)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Explicitly replace the frozen source snapshot")
    parser.add_argument("--sites", type=int, default=30)
    args = parser.parse_args()
    acquisition = Acquisition(args.refresh)
    raw_dir = ROOT / "data/raw/cdc"
    metadata = json.loads(acquisition.get(BASE + "/api/views/" + DATASET + ".json", raw_dir / "metadata.json"))
    totals = acquisition.json({"$select": "count(*) as records,count(distinct site) as sites,min(sample_collect_date) as first,max(sample_collect_date) as last"}, "totals.json")
    source_units = acquisition.json({"$select": "source,pcr_target_units,count(*) as n", "$group": "source,pcr_target_units", "$order": "n DESC", "$limit": 100}, "source_units.json")
    keys = ",".join(GROUP_KEYS)
    groups = acquisition.json({"$select": keys + ",count(*) as n,count(distinct sample_collect_date) as days,min(sample_collect_date) as first,max(sample_collect_date) as last", "$where": BASE_WHERE + " AND sample_collect_date < '2024-01-01'", "$group": keys, "$limit": 10000, "$order": "days DESC"}, "training_stream_summaries.json")
    if len(groups) >= 10000:
        raise RuntimeError("Training summary may be truncated")
    eligible, selected = select_streams(groups, args.sites)
    selection = {"training_end_exclusive": TRAIN_END,
                 "validation": ["2024-01-01", "2024-12-31"],
                 "test": ["2025-01-01", SNAPSHOT_MAX_DATE],
                 "base_filter": BASE_WHERE, "minimum_training_days": 200,
                 "minimum_training_span_days": 730, "last_training_sample_on_or_after": "2023-12-01",
                 "selection_rule": "Round-robin across alphabetically sorted states; within each state descending training distinct-day count then numeric site ID; at most one stream per site. No validation/test availability or outcomes used.",
                 "training_groups": len(groups), "eligible_streams": len(eligible),
                 "selected": selected}
    dump(ROOT / "data/manifests/cdc_selection.json", selection)
    all_rows, audits = [], []
    for i, stream in enumerate(selected):
        where = " AND ".join(k + " = " + sql_literal(stream[k]) for k in GROUP_KEYS)
        where += " AND sample_location = 'wwtp' AND sample_collect_date <= '" + SNAPSHOT_MAX_DATE + "'"
        raw = acquisition.json({"$select": ",".join(DOWNLOAD_COLUMNS), "$where": where, "$order": "sample_collect_date,record_id", "$limit": 10000}, stream["stream_id"] + ".json")
        if len(raw) >= 10000:
            raise RuntimeError("Stream response may be truncated")
        rows, audit = clean_stream(raw, stream)
        all_rows.extend(rows)
        audits.append({"stream_id": stream["stream_id"], "site": stream["site"], "state": stream["state_territory"], **audit})
        print(f"{i + 1}/{len(selected)} {stream['stream_id']}: {len(rows)} clean dates; test={audit['test_days']}", flush=True)
    if not all_rows:
        raise RuntimeError("No clean observations")
    output_path = ROOT / "data/processed/cdc_observations.csv"
    write_csv(output_path, all_rows)
    dump(ROOT / "data/manifests/cdc_cleaning_audit.json", {
        "rules": {"concentration": "Raw pcr_target_avg_conc, exact copies/l wastewater only. Nondetect or raw zero uses LOD/2 ONLY for model input, with explicit censor flags and bounds; no positive LOD -> excluded.",
                  "target": "y = log10(1 + concentration); censored values are not exact ground truth; label_exact=0.",
                  "quality": "Exclude positive no-template controls and known inhibition unless explicitly adjusted. Unknown quality flags retained.",
                  "daily_aggregation": "Median of model concentrations within the same stable stream/date; any censored member flags aggregated target as censored; bounds are medians of sample bounds.",
                  "missing_days": "No interpolation or daily filling performed during acquisition.",
                  "availability": "Collection dates only. date_updated is the current processing timestamp, not a historical release timestamp. This is a retrospective snapshot, not a true real-time vintage."},
        "totals": dict(sum((collections.Counter({k: v for k, v in a.items() if isinstance(v, int)}) for a in audits), collections.Counter())),
        "streams": audits,
    })
    manifest_path = ROOT / "data/manifests/cdc_acquisition.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() and not args.refresh else None
    dump(manifest_path, {"dataset": DATASET, "official_url": BASE + "/Public-Health-Surveillance/CDC-Wastewater-Data-for-SARS-CoV-2/" + DATASET,
                         "dataset_rows_updated_utc": dt.datetime.fromtimestamp(metadata["rowsUpdatedAt"], dt.timezone.utc).isoformat(),
                         "retrieved_date": "2026-10-31", "live_totals": totals, "source_units": source_units,
                         "license_note": "CDC metadata lists public access. Source-specific WastewaterSCAN research-contact clause exists; no WastewaterSCAN rows acquired for this benchmark.",
                         "requests": previous["requests"] if previous and not acquisition.bytes else acquisition.requests,
                         "output": {"path": str(output_path.relative_to(ROOT)), "sha256": sha256(output_path), "rows": len(all_rows)},
                         "snapshot_network_bytes": acquisition.bytes})
    print(json.dumps({"observations": len(all_rows), "sites": len(selected), "downloaded_bytes": acquisition.bytes, "output": str(output_path)}))


if __name__ == "__main__":
    main()
