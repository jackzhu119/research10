from itertools import permutations,product
import unittest
import numpy as np
from candidate_graph import invariant,ceiling,radius_bound,designs,rates


class CandidateTests(unittest.TestCase):
    def test_directed(self):
        for n in range(2,5):
            seq=np.array(list(permutations(range(n))))
            mask=~np.eye(n,dtype=bool)
            truth=np.ones(n,bool)
            for bits in product([0,1],repeat=int(mask.sum())):
                q=np.eye(n,dtype=bool);q[mask]=bits
                hits=rates(seq,q,truth)[0]
                for w in [np.ones(n),np.arange(n)+1,np.arange(n)]:
                    p=w/w.sum()
                    v=hits@p
                    best,order=ceiling(q,p)
                    self.assertAlmostEqual(best,v.max())
                    self.assertAlmostEqual(best,float(rates(-np.argsort(order),q,truth)[0]@p))
                    self.assertEqual(invariant(q,p),np.ptp(v)<1.e-14)

    def test_indexed_trials(self):
        rng=np.random.default_rng(1)
        for r in range(5):
            for m in range(2,18):
                a,d=designs(m+2*r,r)
                p=np.zeros(len(a));q=rng.random(m);p[a]=q/q.sum()
                self.assertAlmostEqual(ceiling(d['selected'],p)[0],radius_bound(p[a],r))
                v=a/m
                self.assertTrue(invariant(d['fixed'],v))
                self.assertTrue(invariant(d['blocked'],v))
                self.assertFalse((d['blocked'][a]&~d['selected'][a]).any())
                self.assertEqual(invariant(d['selected'],v),r==0)
                s=rng.integers(4,size=(5,len(a)))
                np.testing.assert_allclose(rates(s,d['fixed'],a)[0].mean(1),1/m)
                np.testing.assert_allclose(rates(s,d['blocked'],a)[0].mean(1),min(r+1,m)/m)
                self.assertTrue((rates(s,d['selected'],a)[0].mean(1)<=radius_bound(v[a],r)+1.e-12).all())

    def test_degenerate(self):
        with self.assertRaises(ValueError):invariant(np.eye(3),[.2,.3,.5])
        with self.assertRaises(ValueError):ceiling(np.zeros((3,3),bool),[.2,.3,.5])
        with self.assertRaises(ValueError):radius_bound([.6,.5],1)
        with self.assertRaises(ValueError):designs(3,1)
