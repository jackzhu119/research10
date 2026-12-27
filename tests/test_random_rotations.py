import unittest
import numpy as np
from random_rotations import distribution,predict
from verify_random_rotations import brute
from pair_exclusion import overlap


class RandomRotationTests(unittest.TestCase):
    def test_extreme(self):
        for d,m,k in [(1,8,6),(2,6,4),(2,2,2),(2,4,1)]:
            g=np.zeros((d*m*k,d*m*k),bool)
            self.assertAlmostEqual(predict(d,m,g)['rate'],1/m**d)
            self.assertAlmostEqual(predict(d,m,g)['pos'],0.)
            h=np.logical_not(np.eye(4,dtype=bool))
            self.assertAlmostEqual(predict(1,2,h)['rate'],.5)

    def test_finite(self):
        for d,m,k in [(1,3,3),(2,2,2)]:
            for r in [1,2,3]:
                g=overlap(np.arange(d*m*k),r)
                p,q,n=brute(d,m,k,g)
                np.testing.assert_allclose(distribution(d,m,g),p,atol=1.e-12)
                self.assertAlmostEqual(predict(d,m,g)['rate'],q)

    def test_reject(self):
        with self.assertRaises(ValueError):predict(1,3,overlap(np.arange(9),5))
        with self.assertRaises(ValueError):predict(2,2,overlap(np.arange(9),1))
        with self.assertRaises(ValueError):distribution(1,3,np.ones((6,6),bool))
        with self.assertRaises(ValueError):distribution(1,3,np.ones((6,6),float))
