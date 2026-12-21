import unittest
from itertools import product
import numpy as np
from iid_history import infer,twin,count
from permutation_clock import Clocks

class IndependentTests(unittest.TestCase):
    def test_physical(self):
        for route in ['H','HV','HH']:
            z,d=twin(18,route)
            self.assertTrue(all(x['events']==8 for x in count(z,d)))
            w=2*len(route);n=4
            a=z.prompt[:w]
            q=Clocks(z.packets[:w+n+1],route,z.initial)
            p,alive=infer(q,a,n)
            orders=np.array([tuple(a)+b+(1,) for b in product(range(1,w+1),repeat=n)])
            mismatch=q.mismatch(orders,w)
            for i in range(n+1):
                rows=orders[mismatch>w+i,w:-1]
                modal=np.stack([(rows==k).mean(0) for k in range(1,w+1)],-1)
                np.testing.assert_array_equal(modal,p[i])
                self.assertEqual(len(rows),alive[i]*w**(n-i))
    def test_initial_packet(self):
        for k in ['H','HH','HV']:
            z,d=twin(2,k)
            w=2*len(k)
            np.testing.assert_array_equal(z.prompt[:w],d[:w])
            self.assertFalse(np.array_equal(z.prompt,d))
    def test_log_tails(self):
        from scipy.stats import t,binomtest
        from stats_common import holm
        from log_prob import log_student,log_sign,holm_log10
        for u in [0,.1,9,10,15,25]:
            for df in [1,21,2047]:
                self.assertAlmostEqual(np.log(2*t.sf(u,df)),log_student(-u,df),10)
        for a,b in [(1,6),(0,0),(2,2),(12,11),(211,2)]:
            self.assertAlmostEqual(np.log(binomtest(a,a+b).pvalue) if a+b else 0.,log_sign(a,b),10)
        self.assertAlmostEqual(log_sign(2045,0),-2044*np.log(2))
        p=[.6,.05,.005,.4,.1]
        np.testing.assert_allclose(10**holm_log10(np.log10(p)),holm(p))
