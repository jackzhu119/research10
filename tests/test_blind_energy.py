import unittest
from itertools import product,permutations
import numpy as np
from blind_energy import score,truth_scale

class Energy(unittest.TestCase):
    def test_exact_expectation(self):
        for k in [2,3]:
            y=np.array([sum(q,()) for q in product(permutations(range(k)),repeat=3)])
            m=np.arange(k*2).reshape(k,2)
            target=2*np.sum(np.var(m,axis=0))/(k-1)
            self.assertAlmostEqual(score(m[y],k)[:,0].mean(),target)
            self.assertAlmostEqual(truth_scale(m[y[0]],y[0],k),target)
    def test_orthogonal(self):
        g=np.random.default_rng(312)
        x=g.normal(size=(63,15));q=np.linalg.qr(g.normal(size=(15,15)))[0]
        np.testing.assert_allclose(score(x,4),score(x@q+g.normal(size=15),4),atol=1.e-12)
        np.testing.assert_allclose(score(np.arange(63)[:,None]*np.ones((1,5)),4),0.,atol=1.e-12)
        self.assertAlmostEqual(score(x,4).sum(),0.)
