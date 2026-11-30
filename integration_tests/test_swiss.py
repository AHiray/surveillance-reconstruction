"""Offline preprocessing checks: observation identity, zeros, dilution and splits."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_swiss import RAW, digest, prepare_swiss


class SwissPreparationTests(unittest.TestCase):
    def prepare(self, rows):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            return prepare_swiss(path, validation_start="2024-07-01", test_start="2025-01-01")

    def row(self, date="2024-06-30", concentration=10, replicate=1, dilution=3, **changes):
        return {"wastewater_treatment_plant.name": "Plant", "ara_id": 42,
            "collection_date": date + "T00:00:00Z", "target": "SARS-N2", "assay": "respv6",
            "gc_per_lww": concentration, "replicate_id": replicate, "dilution": dilution,
            "flow": 100, "population": 1000, "total_droplets": 20000, **changes}

    def test_observed_zeros_replicate_mean_and_calendar_splits(self):
        rows = [self.row(concentration=0), self.row(concentration=20, replicate=2),
                self.row("2024-07-01", 0), self.row("2025-01-01", 0, flow=0)]
        frame, _ = self.prepare(rows)
        self.assertEqual(frame.concentration.tolist(), [10, 0, 0])
        self.assertEqual(frame.n_replicates.tolist(), [2, 1, 1])
        self.assertEqual(frame.split.tolist(), ["train", "validation", "test"])
        self.assertEqual(frame.label_exact.tolist(), [1, 1, 1])
        self.assertEqual(frame.is_censored.sum(), 0)
        self.assertTrue(frame.lod.isna().all())
        self.assertEqual(frame.flow_valid.tolist(), [1, 1, 0])
        np.testing.assert_allclose(frame.y, np.log10([11, 1, 1]))
        self.assertEqual(frame.date.tolist(), ["2024-06-30", "2024-07-01", "2025-01-01"])

    def test_excludes_whole_multidilution_date_and_other_assays(self):
        rows = [self.row(), self.row(replicate=2, dilution=5),
                self.row("2024-07-01", 100), self.row("2024-07-02", assay="respv4"),
                self.row("2024-07-03", target="SARS-N1")]
        frame, audit = self.prepare(rows)
        self.assertEqual(frame.date.tolist(), ["2024-07-01"])
        self.assertEqual(frame.concentration.iloc[0], 100)  # No second dilution correction.
        self.assertEqual(audit["excluded_multiple_dilution_rows"], 2)
        self.assertEqual(len(audit["excluded_multiple_dilution_site_dates"]), 1)

    def test_rejects_ambiguous_identity_or_invalid_measurements(self):
        cases = [[self.row(), self.row()],
                 [self.row(), self.row(replicate=2, flow=101)],
                 [self.row(concentration=-1)], [self.row(total_droplets=0)]]
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.prepare(rows)

    def test_snapshot_lineage_and_agreement_with_single_dilution_audit(self):
        manifest = json.loads((ROOT / "data/manifests/swiss_acquisition.json").read_text())
        expected = next(r["sha256"] for r in manifest["requests"] if r["path"].endswith(".csv"))
        self.assertEqual(digest(RAW), expected)
        frame, audit = prepare_swiss(validation_start="2024-07-01", test_start="2025-01-01")
        self.assertEqual((len(frame), frame.site.nunique(), frame.is_reported_zero.sum()), (5525, 14, 19))
        self.assertEqual(audit["excluded_multiple_dilution_rows"], 16)
        self.assertFalse(frame.duplicated(["stream_id", "date"]).any())
        original = pd.read_csv(ROOT / "results/domain_audit/swiss_daily_exploratory.csv.gz")
        original = original[(original.target == "SARS-N2") & (original.n_dilutions == 1)]
        paired = frame.merge(original, on=["site", "date"], validate="one_to_one", suffixes=("", "_audit"))
        self.assertEqual(len(paired), len(frame))
        np.testing.assert_allclose(paired.concentration, paired.concentration_audit)
        self.assertTrue(frame.units.eq("copies/l wastewater").all())


if __name__ == "__main__":
    unittest.main()
