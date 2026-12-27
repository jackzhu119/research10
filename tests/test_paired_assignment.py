import unittest
import numpy as np
from paired_assignment import couple
from reciprocal_mass import evaluate,plan


class PairedAssignmentTests(unittest.TestCase):
    def test_manifest(self):
        t=np.array([1,1,0]);m=np.array([[.25,0],[.75,0],[0,1]])
        a=couple(t,m)
        z=np.array([[2.,-3],[1,8],[2,1]])
        self.assertEqual(a.evaluate(z)['assignment'],.75)
        self.assertEqual(a.evaluate(z)['auc'],.875)
        self.assertEqual(a.evaluate(z+[0,50])['auc'],.5)
        self.assertEqual(a.evaluate(z+[0,50])['assignment'],.75)
        self.assertEqual(a.evaluate(np.zeros_like(z))['tied'],1.)
        with self.assertRaises(ValueError):couple(t,m,[1,2,2])
        with self.assertRaises(ValueError):couple(t,m*[1,.5])
        with self.assertRaises(ValueError):couple(t,m*[0,1])
        with self.assertRaises(ValueError):a.evaluate(z*[1,np.inf])

    def test_margin_summary(self):
        rng=np.random.default_rng(549)
        for k in range(20):
            t=rng.integers(0,8,size=34)
            a=(rng.random((len(t),8))<.75)&(np.arange(8)!=t[:,None])
            m,_=plan(t,a)
            z=rng.integers(-3,5,size=m.shape)
            perm=rng.permutation(len(t));b=couple(t,m)
            q=b.evaluate(z)
            self.assertAlmostEqual(q['auc'],evaluate(t,z,m))
            r=couple(t[perm],m[perm]).evaluate(z[perm])
            for field in q:self.assertAlmostEqual(r[field],q[field])
            h=b.evaluate(z+rng.integers(0,10,size=8)+rng.integers(0,10,size=(len(z),1)))
            for f in ['margin','assignment','tied']:self.assertAlmostEqual(q[f],h[f])

    def test_no_information(self):
        t=np.array([0,0]);w=np.zeros((2,3))
        self.assertTrue(np.isnan(couple(t,w).evaluate(w)['assignment']))
