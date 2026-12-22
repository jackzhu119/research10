import unittest
import numpy as np
from cmt_kinematic import onset,velocity,sign,meaneyes,markertimes
class Hand(unittest.TestCase):
    def test_duration(self):
        tm=np.arange(-200,1800)
        sm=6.*((tm>=1)&(tm<69))
        self.assertIsNone(onset(tm,sm))
        sm[tm==69]=6
        self.assertEqual(tm[onset(tm,sm)],30)
        sm[tm==90]=130.
        self.assertIsNone(onset(tm,sm))
    def test_velocity(self):
        t=np.arange(1.,5.,.005)
        a,_=velocity(t,3.,np.maximum(t-3.25,0)*42,np.zeros(len(t)),700.)
        self.assertAlmostEqual(a['pv'],42.,places=7)
        self.assertAlmostEqual(a['rt']+a['mt'],700.)
        self.assertLess(abs(a['rt']-250),18)
    def test_missing(self):
        a=meaneyes(np.array([[2,np.nan,np.nan],[1,0,np.nan]]))
        np.testing.assert_allclose(a,[1.5,0,np.nan]);self.assertEqual(sign(a[-1]),0)
        self.assertIsNone(markertimes(None,np.array([1,0,1,2]),1,2))
