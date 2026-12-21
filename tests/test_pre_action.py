import unittest
import numpy as np
from pre_action import reference,adjacent,asym
from itertools import permutations

class DesignTest(unittest.TestCase):
    def test_exact(self):
        y=np.array(list(permutations(range(4)))).ravel()
        rnd=np.random.default_rng(690)
        # Every vote is fixed by the known prefix.
        v=[];bank={}
        for row in y.reshape(-1,4):
            for i in range(4):
                val=bank.setdefault(tuple(row[:i]),rnd.dirichlet(np.ones(4)))
                v.append(val)
        a,q,prev,lag=reference(y,np.array(v))
        np.testing.assert_allclose((a-q).reshape(-1,4).mean(0),0.,atol=1.e-12)
        np.testing.assert_allclose(a[3::4],q[3::4])
        with self.assertRaises(ValueError):reference(np.zeros_like(y),np.array(v))
    def test_interruption(self):
        v=dict(sample=np.array([0,3500,7500,15000,18500]))
        np.testing.assert_array_equal(adjacent(v,np.arange(5)),[0,1,1,0,1])
        np.testing.assert_allclose(asym(np.eye(13)[None]),0,atol=1.e-13)
