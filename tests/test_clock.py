import numpy as np
from unittest import TestCase
from continuous_clock import Stream,projection,synchronization,signflip,support

class Clock(TestCase):
    def test_linear(self):
        r=np.random.default_rng(58);n=1700
        a=Stream(r.normal(size=(n,62)),np.zeros((n,2)),r.normal(size=(n,2)),[10],[1610],
                  r.normal(size=(n,3,2)),r.normal(size=(n,3)))
        u=projection(a)
        a.cursor=np.roll(u,2,axis=0).cumsum(0)
        z=synchronization(a,10,1610,2)
        for h in z:
            self.assertAlmostEqual(h['matched'],1.)
            self.assertAlmostEqual(h['raw_velocity'],1.)
        t=support(10,1610,[-23,2,27])
        self.assertEqual((t.min(),t.max()),(41,1586))
    def test_exact(self):
        self.assertEqual(signflip([1]*8),2/256)
        self.assertEqual(signflip([0]*8),1.)
