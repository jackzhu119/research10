import unittest
import numpy as np
from neutral_eval import advance,choices
class TestNeutral(unittest.TestCase):
    def test_active(self):
        rng=np.random.default_rng(15)
        a=rng.uniform(.5,1.,size=(18,2))
        x=rng.uniform(.5,1.,size=(100,2))
        scores,_=choices(a,x)
        for name,values in scores.items():
            for d in [1,2]:
                u=advance(values,d)
                v=advance(values[:25],d)
                np.testing.assert_array_equal(u[0][25],v[0][25])
        q=np.zeros((8,2))
        self.assertNotIn(25,advance(q,2)[0])
        q[1,0]=100.
        u=advance(q,2)
        self.assertEqual(u[1:],(1,2))
        np.testing.assert_array_equal(u[0][25],[1.,0.,0.,0.])
    def test_missing(self):
        q,fit=choices(np.ones((18,2)),np.ones((60,2)))
        self.assertIsNone(fit)
        self.assertNotIn('relative',q)
