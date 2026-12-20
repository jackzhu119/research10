import unittest
import numpy as np
from passage_interval import bounds,intersection

class TestPassage(unittest.TestCase):
    def test_touch_and_ties(self):
        self.assertEqual(bounds([-1,2]),(1,1,1))
        self.assertEqual(bounds([-5]),(0,5,2))
        self.assertEqual(intersection([[1,2],[2,3],[1,3],[2,2]],[2,2,3,3]),(0,2,2,4))
        with self.assertRaises(ValueError):bounds([])
    def test_all_steps(self):
        g=np.random.default_rng(86)
        for _ in range(300):
            x=g.normal(size=g.integers(1,80))
            lo,hi,side=bounds(x)
            for D in [lo,hi,1.,2.,4.,8.,.5*(lo+hi)]:
                if D<=0:continue
                stop=np.flatnonzero(abs(np.cumsum(x))>=D)
                self.assertEqual(lo<D<=hi,bool(len(stop) and stop[0]==len(x)-1))
                if lo<D<=hi:self.assertEqual(side,1+(x.cumsum()[-1]<0))
    def test_simulated_invariance(self):
        g=np.random.default_rng(234)
        data=[]
        for _ in range(60):
            z=g.normal(size=800)
            k=np.flatnonzero(abs(z.cumsum())>=10.)
            if len(k):data.append(z[:k[0]+1])
        self.assertGreater(len(data),40)
        for c in (1.,-.025,132.1):
            a=[bounds(x*c)[:2] for x in data]
            m,n,h,k=intersection(a,np.arange(len(a))%2)
            self.assertEqual((m,h),(n,k))
