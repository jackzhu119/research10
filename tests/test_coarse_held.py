import unittest
import numpy as np
from coarse_held import compatible,frontier,audit,scores,graph_of

class HeldTests(unittest.TestCase):
    def test_grid(self):
        for d in [1,4,9,20]:
            h=frontier([3,2,7],[3,5,7],d)
            compatible(h,limit=10)
            t=np.r_[np.arange(11),np.inf];f,g=h.scores(t,t)
            self.assertTrue((f[:,None]<=g)[graph_of(t,t,d)].all())
    def test_same_logs(self):
        x=np.array([[1000,1000]]*2)
        m,h=audit(x,x)
        self.assertEqual(m['all_cost_bits'],1.)
        self.assertEqual(m['time_hist_bits_resubstitution'],0.)
        self.assertTrue(np.all(scores(x,x,h,3)>0))
        self.assertTrue(np.all(np.isfinite(scores(x+2000,x+2000,h,3))))
