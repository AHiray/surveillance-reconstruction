"""Offline scientific-integrity checks for the frozen wastewater snapshots.

These tests validate source lineage, temporal cohort selection, measurement
semantics and censoring independently of the forecasting implementation.
"""
import collections
import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import sys
import unittest
import urllib.parse
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from acquire_cdc import GROUP_KEYS, clean_stream, select_streams


def read_json(relative):
    return json.loads((ROOT / relative).read_text())


def read_csv(relative):
    with (ROOT / relative).open(newline="") as f:
        return list(csv.DictReader(f))


class FrozenDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cdc = read_csv("data/processed/cdc_observations.csv")
        cls.stanford = read_csv("data/processed/stanford_observations.csv")
        cls.selection = read_json("data/manifests/cdc_selection.json")
        cls.audit = read_json("data/manifests/cdc_cleaning_audit.json")
        cls.raw = {
            stream["stream_id"]: read_json("data/raw/cdc/" + stream["stream_id"] + ".json")
            for stream in cls.selection["selected"]
        }

    def test_source_and_output_checksums(self):
        for name in ("cdc", "stanford"):
            manifest = read_json("data/manifests/" + name + "_acquisition.json")
            for entry in manifest["requests"] + [manifest["output"]]:
                with self.subTest(path=entry["path"]):
                    payload = (ROOT / entry["path"]).read_bytes()
                    self.assertEqual(hashlib.sha256(payload).hexdigest(), entry["sha256"])
                    if "bytes" in entry:
                        self.assertEqual(len(payload), entry["bytes"])
        metadata = ET.parse(ROOT / "data/raw/stanford/metadata.xml")
        files = {f.attrib["id"]: f for f in metadata.findall("./contentMetadata/resource/file")}
        for name in ("README.txt", "SanJose_20201115-20220915.csv"):
            self.assertEqual(hashlib.md5((ROOT / "data/raw/stanford" / name).read_bytes()).hexdigest(),
                             files[name].findtext("checksum[@type='md5']"))
        self.assertEqual(metadata.findtext("./rightsMetadata/use/license"),
                         "https://creativecommons.org/licenses/by/4.0/legalcode")

    def test_selection_is_reproduced_from_prevalidation_summaries(self):
        summaries = read_json("data/raw/cdc/training_stream_summaries.json")
        self.assertTrue(all(row["last"] < "2024-01-01" for row in summaries))
        manifest = read_json("data/manifests/cdc_acquisition.json")
        query_entry = next(r for r in manifest["requests"] if r["path"].endswith("training_stream_summaries.json"))
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(query_entry["url"]).query)
        self.assertIn("sample_collect_date < '2024-01-01'", query["$where"][0])
        self.assertNotIn("pcr_target_avg_conc", query["$select"][0])
        eligible, selected = select_streams(summaries)
        self.assertEqual(len(eligible), 57)
        self.assertEqual(selected, self.selection["selected"])
        self.assertEqual(select_streams(list(reversed(summaries)))[1], selected)
        self.assertEqual(len({r["site"] for r in selected}), 30)
        for row in selected:
            self.assertGreaterEqual(int(row["days"]), 200)
            self.assertGreaterEqual((dt.date.fromisoformat(row["last"]) - dt.date.fromisoformat(row["first"])).days, 730)
            self.assertGreaterEqual(row["last"], "2023-12-01")
            self.assertLess(row["last"], "2024-01-01")
        # All selected sites persist in the frozen cohort, including those with
        # no test observations. Outcome-dependent replacement would violate this.
        audit_ids = {r["stream_id"] for r in self.audit["streams"]}
        self.assertEqual(audit_ids, {r["stream_id"] for r in selected})
        self.assertEqual(sum(r["test_days"] == 0 for r in self.audit["streams"]), 11)

    def test_stream_identity_units_and_source_do_not_change(self):
        for stream in self.selection["selected"]:
            for row in self.raw[stream["stream_id"]]:
                self.assertEqual({k: row.get(k) for k in GROUP_KEYS}, {k: stream[k] for k in GROUP_KEYS})
                self.assertEqual(row["source"], "State_Territory")
                self.assertEqual(row["sample_matrix"], "raw wastewater")
                self.assertEqual(row["sample_location"], "wwtp")
                self.assertEqual(row["pcr_target_units"], "copies/l wastewater")
        # Technical/biological replicates are already aggregated upstream; the
        # present snapshot has one unique sample record per selected site/day.
        raw_rows = [r for rows in self.raw.values() for r in rows]
        self.assertEqual(len(raw_rows), 10697)
        self.assertEqual(len({r["record_id"] for r in raw_rows}), len(raw_rows))
        self.assertEqual(len({(r["site"], r["sample_id"]) for r in raw_rows}), len(raw_rows))
        self.assertEqual(len({(r["site"], r["sample_collect_date"]) for r in raw_rows}), len(raw_rows))

    def test_processed_rows_are_unique_and_splits_are_chronological(self):
        specs = [(self.cdc, "2024-01-01", "2025-01-01", {"train": 7163, "validation": 1453, "test": 1272}),
                 (self.stanford, "2021-11-15", "2022-05-15", {"train": 365, "validation": 181, "test": 124})]
        for rows, train_end, test_start, counts in specs:
            self.assertEqual(len({(r["stream_id"], r["date"]) for r in rows}), len(rows))
            self.assertEqual(dict(collections.Counter(r["split"] for r in rows)), counts)
            for row in rows:
                dt.date.fromisoformat(row["date"])
                expected = "train" if row["date"] < train_end else "validation" if row["date"] < test_start else "test"
                self.assertEqual(row["split"], expected)
                self.assertTrue(math.isfinite(float(row["y"])))

    def test_raw_lineage_qc_and_nondetect_semantics(self):
        lookup = {(stream, r["sample_collect_date"]): r for stream, rows in self.raw.items() for r in rows}
        kept = {(r["stream_id"], r["date"]) for r in self.cdc}
        excluded_known_inhibition = 0
        for key, raw in lookup.items():
            invalid = raw.get("inhibition_detect") == "yes" and raw.get("inhibition_adjust") != "yes"
            if invalid:
                excluded_known_inhibition += 1
                self.assertNotIn(key, kept)
            else:
                self.assertIn(key, kept)
        self.assertEqual(excluded_known_inhibition, 809)
        positive_nondetects = 0
        for row in self.cdc:
            raw = lookup[(row["stream_id"], row["date"])]
            self.assertNotEqual(raw.get("ntc_amplify"), "yes")
            raw_value = float(raw["pcr_target_avg_conc"])
            self.assertEqual(float(row["raw_concentration"]), raw_value)
            censored = raw.get("pcr_target_detect") == "no" or raw_value == 0
            self.assertEqual(int(row["is_censored"]), int(censored))
            self.assertEqual(int(row["label_exact"]), int(not censored))
            concentration = float(row["concentration"])
            if censored:
                lod = float(raw["lod_sewage"])
                self.assertGreater(lod, 0)
                self.assertLessEqual(raw_value, lod)
                self.assertEqual(concentration, lod / 2)
                self.assertEqual(float(row["censor_lower"]), 0)
                self.assertEqual(float(row["censor_upper"]), lod)
                positive_nondetects += raw_value > 0
            else:
                self.assertEqual(concentration, raw_value)
                self.assertEqual(float(row["censor_lower"]), concentration)
                self.assertEqual(float(row["censor_upper"]), concentration)
            self.assertAlmostEqual(float(row["y"]), math.log10(1 + concentration), places=12)
            self.assertEqual(int(row["n_samples"]), 1)
        self.assertEqual(positive_nondetects, 201)
        self.assertEqual(sum(int(r["is_censored"]) for r in self.cdc), 1441)

    def test_audit_counts_reconcile_with_processed_snapshot(self):
        totals = self.audit["totals"]
        self.assertEqual(totals["input_rows"] - totals["excluded_unadjusted_inhibition"], len(self.cdc))
        for split in ("train", "validation", "test"):
            subset = [r for r in self.cdc if r["split"] == split]
            self.assertEqual(totals[split + "_days"], len(subset))
            self.assertEqual(totals[split + "_censored_days"], sum(int(r["is_censored"]) for r in subset))
        for stream in self.audit["streams"]:
            rows = [r for r in self.cdc if r["stream_id"] == stream["stream_id"]]
            self.assertEqual(stream["output_days"], len(rows))
            for split in ("train", "validation", "test"):
                self.assertEqual(stream[split + "_days"], sum(r["split"] == split for r in rows))

    def test_stanford_daily_coverage_and_distinct_log_transform(self):
        raw = read_csv("data/raw/stanford/SanJose_20201115-20220915.csv")
        source = {dt.datetime.strptime(r["Date"], "%m/%d/%Y").date().isoformat(): r for r in raw}
        dates = sorted(dt.date.fromisoformat(r["date"]) for r in self.stanford)
        self.assertEqual(len(dates), (dates[-1] - dates[0]).days + 1)
        self.assertTrue(all((b - a).days == 1 for a, b in zip(dates, dates[1:])))
        for row in self.stanford:
            original = source[row["date"]]
            ratio = float(original["N_PMMoV"])
            self.assertGreater(ratio, 0)
            self.assertEqual(float(row["concentration"]), ratio)
            self.assertAlmostEqual(float(row["y"]), math.log10(ratio), places=12)
            self.assertEqual(row["transform"], "log10")
            self.assertEqual(row["units"], "N/PMMoV unitless ratio")
            self.assertEqual(int(row["is_censored"]), 0)
            self.assertEqual(int(row["label_exact"]), 1)
            self.assertAlmostEqual(float(row["raw_y"]), math.log10(1 + float(original["N_Gene_gc_g_dry_weight"])), places=12)

    def test_cleaner_rejects_invalid_measurements_and_preserves_censoring(self):
        stream = self.selection["selected"][0]
        base = {k: stream[k] for k in GROUP_KEYS}
        base.update(record_id="synthetic", sample_collect_date="2023-12-10", pcr_target_avg_conc="0",
                    pcr_target_detect="no", lod_sewage="100", ntc_amplify="no", inhibition_detect="no")
        rows, _ = clean_stream([base], stream)
        self.assertEqual(rows[0]["concentration"], 50)
        self.assertEqual(rows[0]["label_exact"], 0)
        for change, reason in [({"lod_sewage": ""}, "excluded_nondetect_without_positive_lod"),
                               ({"ntc_amplify": "yes"}, "excluded_positive_negative_control"),
                               ({"inhibition_detect": "yes", "inhibition_adjust": "no"}, "excluded_unadjusted_inhibition")]:
            rows, audit = clean_stream([{**base, **change}], stream)
            self.assertFalse(rows)
            self.assertEqual(audit[reason], 1)
        with self.assertRaises(ValueError):
            clean_stream([{**base, "pcr_target_units": "copies/g dry sludge"}], stream)
        rows, audit = clean_stream([base, base], stream)
        self.assertEqual(len(rows), 1)
        self.assertEqual(audit["excluded_duplicate_record_id"], 1)


if __name__ == "__main__":
    unittest.main()
