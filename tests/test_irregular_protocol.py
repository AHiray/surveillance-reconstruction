import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/irregular"))
from protocol import CONFIG, panel
from wastewater_fgr.core import forecast_local_level_kalman


class IrregularProtocolTests(unittest.TestCase):
    def setUp(self):
        self.grid = pd.date_range("1949-01-01", "1952-12-31", freq="W-SAT")
        values = np.arange(len(self.grid), dtype=float)
        values[::7] = np.nan
        self.frame = pd.DataFrame(
            dict(y=values, label_exact=np.isfinite(values)), index=self.grid
        )

    def rows(self, frame):
        return panel("tycho", self.grid, {"X": frame})[0]

    def test_future_revisions_leave_forecast_unchanged(self):
        rows = self.rows(self.frame)
        ref = next(
            r for r in rows if r["split"] == "test" and r["condition"] == "block"
        )
        changed = self.frame.copy()
        changed.loc[changed.index > ref["origin"], "y"] *= 20
        other = next(
            r
            for r in self.rows(changed)
            if (r["origin"], r["condition"]) == (ref["origin"], "block")
        )
        self.assertFalse(np.array_equal(ref["truth"], other["truth"]))

        def predict(r):
            x = r["x"]
            pos = np.flatnonzero(np.isfinite(x))
            return forecast_local_level_kalman(len(x) - 1, pos, x[pos], 1)

        np.testing.assert_equal(ref["x"], other["x"])
        np.testing.assert_equal(predict(ref), predict(other))

    def test_panel_counts_targets_boundaries(self):
        rows = self.rows(self.frame)
        for i in range(0, len(rows), 4):
            native, *masked = rows[i : i + 4]
            raw = native["x"]
            for row in masked:
                self.assertEqual(
                    np.isfinite(row["x"]).sum(), (np.isfinite(raw).sum() + 1) // 2
                )
                self.assertTrue(np.isnan(row["x"][np.isnan(raw)]).all())
                np.testing.assert_equal(row["truth"], native["truth"])
                self.assertEqual(row["origin"], native["origin"])
            date = pd.Timestamp(native["origin"])
            for boundary in ("validation", "test"):
                split = pd.Timestamp(CONFIG["tycho"][boundary])
                if date < split:
                    self.assertLess(date + pd.Timedelta(weeks=1), split)
        self.assertTrue(
            any(np.isnan(r["x"][-1]) and np.isfinite(r["raw"][-1]) for r in rows)
        )
