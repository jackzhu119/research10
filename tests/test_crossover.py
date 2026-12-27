import unittest
import numpy as np
from bciaut_matching import matched
from verify_bciaut_matching import credits
from schedule_opportunity import risk
from simultaneous import opportunity
from pair_exclusion import overlap


class BlockCrossoverTests(unittest.TestCase):
    def test_pairing(self):
        rng=np.random.default_rng(558)
        for k in [3,7,10]:
            x=np.stack([rng.permutation(8)for _ in range(50*k)]).ravel()
            y=rng.integers(8,size=50)
            a,tr,q=matched(x,y,3)
            self.assertEqual(len(a),(np.bincount(y)//2).sum())
            np.testing.assert_array_equal(y[a[:,0]],y[a[:,1]])
            np.testing.assert_array_equal(x[tr[0]],x[tr[1]])
            np.testing.assert_array_equal(x[q],np.broadcast_to(np.arange(8),q.shape))
            self.assertEqual(len(np.unique(tr)),tr.size)
            self.assertEqual(len(np.intersect1d(tr,q)),0)
            self.assertEqual(len(np.unique(q)),q.size)
            self.assertEqual(len(np.unique(a)),a.size)
            x[:8]=1
            with self.assertRaises(ValueError):matched(x,y,3)

    def test_score_direction(self):
        a=np.array([[3,3],[6,6]])
        z=np.zeros((2,2,2,8))
        z[0,0,0,3]=1;z[1,1,1,6]=1
        top,auc=credits(z,a)
        self.assertEqual(top[1].mean(),.125)
        self.assertEqual(top[0].mean(),.5625)
        self.assertEqual(auc[0].mean(),.75)
        self.assertEqual(auc[1].mean(),.5)

    def test_contact_exposure(self):
        rng=np.random.default_rng(557)
        for x in [(1,8,5),(2,6,8)]:
            for _ in range(30):
                n=np.prod(x);ix=rng.permutation(n).reshape(*x)
                y=rng.integers(x[1],size=x[0]);g=overlap(np.arange(n),3)
                q,a,b=risk(ix,y,g)
                self.assertAlmostEqual(q,opportunity(ix,y,1,g))
                self.assertTrue(0<=a<=1 and 0<=b<=1)
