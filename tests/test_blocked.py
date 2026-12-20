import unittest
import numpy as np
from blocked_signal import rank_bounds,scores
class Tests(unittest.TestCase):
    def test_bounds(self):
        y=[1.,3.,np.nan];x=[1.,2.,np.nan]
        lo,hi,s,m,n=rank_bounds(y,x)
        self.assertEqual((m,n),(4,9))
        self.assertEqual(s,2.5/4)
        self.assertEqual(lo,rank_bounds([1,3,-5],[1,2,6])[0])
        self.assertEqual(hi,rank_bounds([1,3,6],[1,2,-5])[0])
    def test_scale(self):
        a=np.array([[1.,3.],[4.,9.],[2.,1.]])
        u=scores(*a,0);v=scores(*(a*np.array([6.2,2.2])),0)
        for k in ['D_ratio','A_ratio']:self.assertAlmostEqual(u[k],v[k])
        self.assertEqual(u['D'],5.)
        self.assertEqual(u['A_other'],-3.)
