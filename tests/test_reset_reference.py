import unittest
import numpy as np
from reset_reference import accounting,details

class Balance(unittest.TestCase):
    def test_algebra_and_future(self):
        rng=np.random.default_rng(222)
        for q in [[-1,1],[-1,0,1,0],[-1,1]*5]:
            y=np.concatenate([rng.permutation(q)for _ in range(25)])
            p,a,r=rng.normal(size=(3,len(y)))
            t=accounting(y,p,a,r,len(q))
            d=details(t)
            self.assertAlmostEqual(d['reset_slope'],d['active_slope'])
            self.assertAlmostEqual(d['active_slope']-d['standard_slope'],d['raw_predict']+d['raw_residual'])
            np.testing.assert_array_equal(t.mu.iloc[len(q)-1::len(q)],y[len(q)-1::len(q)])
            u=accounting(-y,p,a,r,len(q))
            np.testing.assert_array_equal(t.reset,u.reset)
            np.testing.assert_array_equal(t.standard,u.standard)
            with self.assertRaises(ValueError):accounting(y[:-1],p[:-1],a[:-1],r[:-1],len(q))
    def test_forced_removal(self):
        y=np.tile([1,-1],8);p=np.tile([0,-1],8)
        a=.25*y
        t=details(accounting(y,p,a,a*0,2))
        self.assertEqual(t['raw_predict'],.5)
        self.assertEqual(t['raw_residual'],0)
        self.assertEqual(t['reset_slope'],.25)
        self.assertEqual(t['standard_slope'],-.25)
