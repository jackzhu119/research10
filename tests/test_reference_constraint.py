import unittest
from fractions import Fraction
from reference_constraint import car,recover,ambiguity,classes
import numpy as np
class Sentinel(unittest.TestCase):
    def test_inverse(self):
        rng=np.random.default_rng(265)
        for m,k in [(4,1),(23,4),(7,3)]:
            x=rng.normal(size=(m,137));x[:k]=0.
            z=car(x);w=np.ones(m);w[k:]=0
            np.testing.assert_allclose(recover(z,w),x,atol=1.e-13)
            s=np.linalg.svd(car(np.eye(m)[:,k:]),compute_uv=False)
            np.testing.assert_allclose(s,np.r_[np.ones(m-k-1),np.sqrt(k/m)])
            y=rng.normal(size=(m,137))
            np.testing.assert_allclose(recover(car(y),w)-y,np.tile(-w@y/w.sum(),(m,1)),atol=1.e-13)
            for i in range(m):
                candidate=z-z[i]
                np.testing.assert_allclose(car(candidate),z,atol=1.e-13)
            with self.assertRaises(ValueError):recover(z,np.r_[1,-1,np.zeros(m-2)])
    def test_extent(self):
        for m in [2,3,7]:
            X=car(np.eye(m))
            lo,hi,d=ambiguity(X@X.T,range(m))
            self.assertAlmostEqual(d,np.sqrt(2));self.assertAlmostEqual(lo,np.sqrt(1-1/m))
            self.assertAlmostEqual(lo,hi)
        X=np.array([[1],[2],[-10],[0],[2]])
        lo,hi,d=ambiguity(X@X.T,range(5))
        np.testing.assert_allclose([lo,hi,d],[6,6,12],atol=1.e-6)
    def test_digital(self):
        x=np.array([[100,100,100],[20,22,24],[1,2,3],[1,3,5],[4,4,4],[3,2,1]])
        c=classes(x,[Fraction(k)for k in [1,1,2,3,4,2]])
        self.assertEqual(c,[[0,4],[1,2],[3],[5]])
