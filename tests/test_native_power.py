import unittest
import numpy as np
from native_power import decompose,arrays,measures,POWER
class PowerTest(unittest.TestCase):
    def test_even_odd(self):
        for fs in [250,1000]:
            t=np.arange(fs//2)/fs
            x=np.stack([3*np.cos(2*np.pi*f*t)+4 for f in [2,8,14,32,46,66,100]])
            a,r=decompose(x)
            np.testing.assert_allclose(a[:,3:],np.eye(7)*4.5,atol=1e-12)
            for k in [False,True]:
                b,r=decompose(np.random.default_rng(fs).normal(size=(4,38,len(t))),k)
                np.testing.assert_allclose(b[...,0],b[...,1]+b[...,2],atol=1e-13)
                self.assertEqual(set(measures(b)),set(POWER))
    def test_spatial(self):
        x=np.random.default_rng(2).normal(size=(6,38,500))
        h=arrays(x);self.assertEqual(h.shape,(6,38,500))
        np.testing.assert_allclose((h[:,:14]**2).sum(1),(h[:,24:]**2).sum(1),atol=1e-12)
        self.assertTrue(np.max(abs(arrays(np.ones((1,38,125)))[:,21:23]))==0)
    def test_nyquist(self):
        x=(-1.)**np.arange(500)
        a,_=decompose(x)
        self.assertAlmostEqual(a[-1],1.)
if __name__=='__main__':unittest.main()
