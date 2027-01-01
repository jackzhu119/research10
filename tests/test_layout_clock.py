import unittest
import numpy as np
from scipy.stats import norm
from layout_clock import clock,expected,actual


class Layout(unittest.TestCase):
    def test_causal(self):
        rng=np.random.default_rng(750)
        a=rng.integers(0,2,(20,5));x=rng.integers(-20,20,20)
        s,m=clock(a,x)
        for j in range(1,len(a)+1):
            np.testing.assert_array_equal(s[j-1],x[:j]@a[:j])
            np.testing.assert_array_equal(m[j-1],np.roll(x[:j],1)@a[:j])
        u,v=clock([[1,0]]*3,[2.**55,1.,-2.**55])
        self.assertEqual(actual(u,0)[0][-1],1)

    def test_expected(self):
        a=np.array([[1,1,0],[0,1,0],[1,0,1]])
        q=expected(a)
        np.testing.assert_allclose(q[0,:2],(.5+norm.cdf(.5))/2)
        self.assertAlmostEqual(q[-1,0],(norm.cdf(np.sqrt(2)/2)+norm.cdf(.5))/2)
        z=clock(a,[1,1,0])[0]
        np.testing.assert_array_equal(actual(z,0)[0],[.5,0,0])
        np.testing.assert_array_equal(actual(z,0)[1],[.75,.5,.5])
        np.testing.assert_array_equal(expected(np.zeros((3,2))),.5)

    def test_invalid(self):
        with self.assertRaises(ValueError):clock([[0,1]],[np.nan])
        with self.assertRaises(ValueError):expected([[2,1]])
        with self.assertRaises(ValueError):actual([[0,1]],2)
