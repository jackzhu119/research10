from itertools import combinations
import unittest
import numpy as np
from scipy.stats import rankdata
from schedule_control import permute
from blocked_signal import rank_bounds

class Tests(unittest.TestCase):
    def test_equivalent(self):
        v=np.array([2.,5.,2.,7.,2.,8.])
        for k in range(1,len(v)):
            for p in combinations(range(len(v)),k):
                ok=np.isin(np.arange(len(v)),p)
                n=k*(len(v)-k)
                a=rank_bounds(v[ok],v[~ok])[0]-.5
                self.assertAlmostEqual(n*a,(rankdata(v)-(len(v)+1)/2)[ok].sum())
    def test_shuffled(self):
        a=np.array([[0.,1.],[1.,0.]])
        d=permute(a,1,np.random.default_rng(88),200)
        np.testing.assert_array_equal(d[:,0],-d[:,1])
        np.testing.assert_array_equal(np.unique(d),[-.5,.5])
