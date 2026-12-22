import unittest
import numpy as np
from address_effect import update,candidate,onset,preference

class AddressTest(unittest.TestCase):
    def test_invariance(self):
        rng=np.random.default_rng(174)
        for L in [3,10,750]:
            banks=[rng.normal(size=L),rng.normal(size=L)]
            for n in [1,2,18,500,990]:
                a,_=onset(banks,np.ones(n),0,1,L,54.6,.03)
                b,_=onset(banks,-rng.normal(size=n),0,0,L,54.6,-.8)
                self.assertAlmostEqual(a['eviction'],a['location'])
                q=[candidate(banks,np.ones(n),k,L) for k in range(2)]
                r=[candidate(banks,np.zeros(n),k,L) for k in range(2)]
                self.assertAlmostEqual(q[0][0]-q[1][0],r[0][0]-r[1][0])
    def test_pending_occupancy(self):
        rng=np.random.default_rng(175)
        for h in range(1,13):
            for n in range(1,19):
                q=rng.normal(size=h);x=rng.normal(size=n);y=np.r_[q,x][-12:]
                before=q.sum()-(q[-1] if len(q)<12 else 0)
                after=y.sum()-(y[-1] if len(y)<12 else 0)
                for c in [10,0,-3]:self.assertAlmostEqual(update(q,x,12,c).sum(),after/len(y)-before/h)
    def test_early_comparison(self):
        self.assertEqual(preference([4,5],[2,-1],1),-1)
        self.assertEqual(preference([4,4],[2,1],2),1)
        self.assertEqual(preference([5,4],[-1,2],1),1)
        self.assertEqual(preference([5,5],[-1,-1],1),0)
