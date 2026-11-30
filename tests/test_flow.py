"""Focused information-boundary and algebra checks for flow reconstruction."""
import unittest

import numpy as np

from wastewater_fgr.core import reconstruction
from wastewater_fgr.flow import flow_reconstruction


class FlowReconstructionTests(unittest.TestCase):
    def test_unavailable_and_outside_context_values_and_flow_are_never_read(self):
        days = np.array([-100, 0, 3, 6, 9, 12, 15])
        values = np.log10(1 + np.array([1, 20, 8, 25, 40, 15, 60]))
        flows = np.array([2, 10, 30, 20, 15, 20, 25], dtype=float)
        observed = np.array([True, True, False, True, True, True, True])
        args = dict(observed=observed, reporting_lag=2, context_length=16)
        expected = flow_reconstruction(12, days, values, flows, **args)
        poisoned_y, poisoned_q = values.astype(object), flows.astype(object)
        # Old context, permanently hidden, unreleased, and future rows.
        unavailable = np.array([0, 2, 5, 6])
        poisoned_y[unavailable] = "unavailable concentration"
        poisoned_q[unavailable] = "unavailable flow"
        actual = flow_reconstruction(12, days, poisoned_y, poisoned_q, **args)
        np.testing.assert_array_equal(actual, expected)

    def test_constant_flow_is_ordinary_linear(self):
        days = np.array([1, 4, 7])
        values = np.log10(1 + np.array([0.0, 100.0, 30.0]))
        expected = reconstruction(9, days, values, "linear", 12)
        actual = flow_reconstruction(9, days, values, np.full(3, 70.0),
                                     context_length=12)
        np.testing.assert_array_equal(actual, expected)

    def test_observed_points_preserved_and_bad_retained_flow_falls_back(self):
        days = np.array([1, 4, 7])
        values = np.log10(1 + np.array([5.0, 20.0, 10.0]))
        flows = np.array([10.0, 30.0, 15.0])
        actual = flow_reconstruction(9, days, values, flows, context_length=12)
        grid_start = -2
        np.testing.assert_array_equal(actual[days - grid_start], values)
        self.assertTrue(np.isnan(actual[:3]).all())
        # Constant load: C*Q=100 at both endpoints. At the interior day,
        # carry-forward Q=10 gives C=10, not ordinary linear concentration.
        worked = flow_reconstruction(2, [0, 2], np.log10([11., 6.]),
                                     [10., 20.], context_length=3)
        np.testing.assert_allclose(worked, np.log10([11., 11., 6.]), atol=1e-14)
        expected = reconstruction(9, days, values, "linear", 12)
        for invalid in (0.0, -1.0, np.nan, np.inf):
            with self.subTest(invalid=invalid):
                bad = flows.copy()
                bad[1] = invalid
                result = flow_reconstruction(9, days, values, bad,
                                             context_length=12)
                np.testing.assert_array_equal(result, expected)


if __name__ == "__main__":
    unittest.main()
