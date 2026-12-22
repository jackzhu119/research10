import unittest
import numpy as np
from midpoint_audit import trace

class OriginTest(unittest.TestCase):
    def test_two_rates(self):
        rng=np.random.default_rng(178)
        x=[rng.normal(size=n)-1 for n in [12,9,5,7,8,3,4,5,16,22]]
        for L in [7,20,150]:
            v=list(trace(x,[0,1]*5,L,2.45))
            self.assertEqual(len(v),4)
            self.assertTrue(all(a['max_error']<1e-12 for a in v))
            if L==7:self.assertEqual(v[-1]['missing'],0)
