import unittest
import numpy as np
from choice_edges import partition,geometry
class TestSeam(unittest.TestCase):
    def test_detrend(self):
        for n in [125,500]:
            x=np.random.default_rng(n).normal(size=(20,n))
            r=np.arange(n)-(n-1)/2
            ix,u,i,b,m=geometry(n,14,100)
            a=partition(x,14,100)
            y=x-(x[:,-1:]-x[:,:1])/(n-1)*r
            b=partition(y,14,100)
            np.testing.assert_allclose(a[:,0],a[:,1]+a[:,3],atol=1e-12)
            np.testing.assert_allclose(a[:,4],b[:,0],atol=1e-12)
            np.testing.assert_allclose(np.diff(r,prepend=r[-1]),np.r_[1-n,np.ones(n-1)])
            z=partition(r,14,100)
            self.assertAlmostEqual(z[1],z[0])
            self.assertAlmostEqual(z[4],0)
            self.assertGreater(z[1],z[2])
            a=partition(i,14,100)
            self.assertAlmostEqual(a[0],a[2])
    def test_shift_and_phase_integral(self):
        for n in [125,500]:
            x=np.random.default_rng(n).normal(size=n)
            a=partition(np.stack([np.roll(x,i)for i in range(n)]),14,32)
            np.testing.assert_allclose(a[:,0],a[0,0],atol=1e-13)
            self.assertAlmostEqual(a[:,1].mean(),a[0,-1])
            self.assertAlmostEqual(a[:,2].mean(),a[0,-1])
if __name__=='__main__':unittest.main()
