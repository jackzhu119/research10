import unittest
from status_transfer import decompose,partitions
import numpy as np
class GapTests(unittest.TestCase):
    def test_decompose(self):
        r=np.random.default_rng(211)
        for j in range(50):
            t=r.integers(1,300,size=(4,5))
            for k in ['axis','cross','sign']:
                a=decompose(t,partitions(4)[k])
                self.assertGreaterEqual(min(a.values()),-1.e-12)
    def test_hidden(self):
        g=partitions(4)['axis']
        t=np.c_[np.zeros(4),np.eye(4)[[2,3,0,1]]]
        a=decompose(t,g)
        self.assertAlmostEqual(a['within_other'],1.)
        self.assertAlmostEqual(a['between'],0.)
