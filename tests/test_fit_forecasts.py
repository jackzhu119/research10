import unittest
import numpy as np
from fit_forecasts import previous,choices,conditional,project
from fit_clinical_score import win,auc


class HistoryTests(unittest.TestCase):
    def test_time_arrow(self):
        x=np.array([1,5,3,6,1,2,1,7])
        g=np.array([0,0,0,1,1,1,2,2])
        # The last membership remains one even if every future input is deleted.
        for n in range(1,len(x)+1):
            np.testing.assert_equal(previous(x[:n],g[:n]),[0,0,0,0,1,0,1,0][:n])
        with self.assertRaises(ValueError):previous([1,1],[0,0])
        with self.assertRaises(ValueError):previous([1,2],[0,2])

    def test_log_odds(self):
        h=np.array([[3,3,1],[3,3,1],[3,3,0.]])
        self.assertAlmostEqual(conditional(h),np.log(2))
        self.assertAlmostEqual(conditional(h[:,[1,0,2]]),np.log(2))
        self.assertAlmostEqual(conditional(h*np.array([2,1,1.])),0.)
        with self.assertRaises(ValueError):conditional(h[:2])

    def test_negative_inquiries(self):
        g=np.repeat(np.arange(3),3)
        y=np.array([1,0,0,0,0,0,0,1,0],bool)
        s=np.array([0,0,0,0,1,1,1,1,0])
        np.testing.assert_equal(choices(g,s,y),[[2,1,1]])
        self.assertAlmostEqual(win(s[:3],y[:3]),1/3)
        self.assertAlmostEqual(auc(s[-3:],y[-3:]),.75)
        y[0:3]=True
        with self.assertRaises(ValueError):choices(g,s,y)
