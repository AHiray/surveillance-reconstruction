import unittest
import numpy as np
from wastewater_fgr.report_feedback import report_feedback
from wastewater_fgr.evaluation import feedback_features, softmax_weights


class ReportFeedbackTests(unittest.TestCase):
    def test_known_calendar_offsets_and_intervals(self):
        f = np.zeros((1, 4, 14))
        f[0, :, 1] = [1, 3, 5, 0]
        f[0, :, 5] = [5, 7, 9, 1]
        yes = np.ones(2, dtype=bool)
        stats, counts = report_feedback(24, np.array([10]), f, np.array([12, 16]),
            np.array([2., 4.]), np.array([2., 8.]), np.array([True, False]), yes, 0, 14, 2.)
        np.testing.assert_array_equal(stats[0], [.25, .25, 1., 1.25])
        self.assertEqual(stats[2:], (1, 2, 16))
        self.assertEqual(counts['nondetect_incidences'], 1)
        self.assertEqual(counts['nondetect_zero_loss_incidences'], 0)

    def fixture(self):
        days = np.arange(64)
        origins = np.arange(0, 64, 7)
        f = np.ones((len(origins), 4, 14)) + np.arange(4)[None,:,None] / 10
        lo = .5 + days / 100
        hi = lo + .5
        exact = days % 3 != 0
        hi[exact] = lo[exact]
        mask = days % 4 != 1
        return origins, f, days, lo, hi, exact, mask

    def test_future_hidden_and_immature_inputs_are_never_read(self):
        args = self.fixture()
        baseline, _ = report_feedback(42, *args, 2, 14, .2)
        for excluded in [args[2] + 2 > 42, ~args[6]]:
            altered = [v.copy() for v in args]
            altered[3][excluded] = np.nan
            altered[4][excluded] = np.nan
            got, _ = report_feedback(42, *altered, 2, 14, .2)
            np.testing.assert_array_equal(got[0], baseline[0])
            self.assertEqual(got[2:], baseline[2:])
        altered = [v.copy() for v in args]
        altered[1][altered[0] + 14 + 2 > 42] = np.nan
        got, _ = report_feedback(42, *altered, 2, 14, .2)
        np.testing.assert_array_equal(got[0], baseline[0])

    def test_singletons_match_original_feedback(self):
        o,f,d,lo,hi,exact,mask = self.fixture()
        exact[:] = True
        old = feedback_features(42,o,f,d,lo,exact,mask,2,14,.2,'cdc')
        new,_ = report_feedback(42,o,f,d,lo,lo,exact,mask,2,14,.2)
        np.testing.assert_allclose(new[0],old[0],rtol=0,atol=0)
        self.assertEqual(new[2:],old[2:])

    def test_horizon_maturity_and_overlap_counts(self):
        o = np.array([0,7,14])
        f = np.ones((3,4,14))
        d = np.array([9,13,16,20])
        yes = np.ones(4,dtype=bool)
        s,c = report_feedback(23,o,f,d,np.zeros(4),np.ones(4)*2,~yes,yes,2,14,1)
        self.assertEqual(s[2:], (2,4,22))
        self.assertEqual(c['target_incidences'],6)
        self.assertEqual(c['nondetect_zero_loss_incidences'],6)
        self.assertEqual(c['nondetect_identical_loss_incidences'],6)
        np.testing.assert_array_equal(softmax_weights(s[0],32,s[2]),[.25]*4)

    def test_short_horizon_excludes_cached_tail_and_next_day(self):
        f=np.ones((1,4,14));f[:,:,7:]=np.nan
        days=np.array([17,18]);yes=np.ones(2,dtype=bool)
        s,_=report_feedback(17,np.array([10]),f,days,np.array([1.,np.nan]),
            np.array([1.,np.nan]),yes,yes,0,7,1)
        np.testing.assert_array_equal(s[0],np.zeros(4))
        self.assertEqual(s[2:],(1,1,17))

    def test_invalid_available_report_rejected(self):
        o,f,d,lo,hi,exact,mask=self.fixture()
        hi[2]=-1
        with self.assertRaises(ValueError):
            report_feedback(42,o,f,d,lo,hi,exact,mask,2,14,1)

    def test_average_windows_not_pooled_target_incidences(self):
        o=np.array([0,7]);d=np.array([2,3,4,10]);yes=np.ones(4,dtype=bool)
        f=np.zeros((2,4,7));f[1]=10
        s,_=report_feedback(14,o,f,d,np.zeros(4),np.zeros(4),yes,yes,0,7,1)
        np.testing.assert_array_equal(s[0],np.full(4,5.))

if __name__ == '__main__':
    unittest.main()
