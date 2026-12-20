import unittest
import numpy as np
from representation_source import extended_raw,burg
class TestRaw(unittest.TestCase):
    def test_ordinary_and_large_dc(self):
        rng=np.random.default_rng(6325)
        a=rng.normal(size=(36,160)).astype('f')
        idx=160*np.arange(len(a))
        np.testing.assert_allclose(burg(a,idx,0),burg(a,idx,3),rtol=1.e-10)
        a+=(np.linspace(-50000,50000,len(a))[:,None]).astype('f')
        u=burg(a,idx,3)
        ref=np.array([extended_raw(s) for s in a])
        np.testing.assert_allclose(u,ref,rtol=1.e-7,atol=0)
        self.assertLess(abs(u/ref-1).mean(),abs(burg(a,idx,0)/ref-1).mean())
