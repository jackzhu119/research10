import unittest
import numpy as np
from cursor import render,reference

class Tests(unittest.TestCase):
    def test_repeats(self):
        v=np.array([1.,.1,-.1,9.,0.,.1])
        a,b,c=render(v,[6])
        np.testing.assert_equal(a,[2048,2048,2048,2057,2057,2057])
        np.testing.assert_equal(b,[2048,2051,2054,2057,np.nan,np.nan])
        np.testing.assert_equal(c,[0,2,1,0,-1,-1])
        self.assertNotEqual(render(v[:3],[3])[1][1],b[1])
    def test_conservation(self):
        rng=np.random.default_rng(83)
        v=[rng.normal(0.,s,n) for n in range(1,153,5) for s in [.08,50,800]]
        a=render(np.concatenate(v),list(map(len,v)))
        b=list(zip(*(reference(x) for x in v),strict=True))
        for u,q in zip(a,b,strict=True):
            np.testing.assert_allclose(u,np.concatenate(q),atol=1.e-10)
    def test_continuous_saturation(self):
        u,_,_=render([-5000.,1.,5.,5000.,-1.,-2.9],[3,3])
        np.testing.assert_equal(u,[204.,205.,210.,3890.,3889.,3886.])
