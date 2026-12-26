import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from itertools import product
from order_library import permutations_of,factor,run

class TestLibrary(unittest.TestCase):
    def test_orbit(self):
        rng=np.random.default_rng(285)
        for width in range(1,6):
            x=rng.normal(size=(width,3));x[-1]=x[0]
            a=np.array(list(product(range(3),repeat=width)))
            f=np.stack([factor(x[pi],a)[0]for pi in permutations_of(width)])
            np.testing.assert_allclose(np.exp(f).mean(0),1,atol=2.e-14)
    def test_forecast(self):
        rng=np.random.default_rng(55948);x=rng.normal(size=(18,3))
        a=rng.integers(3,size=(17,18));t=rng.integers(8,size=a.shape)
        w,p=run(x,a,t,8)
        for i in range(18):
            z=x.copy();z[i//4*4:]+=rng.normal(size=z[i//4*4:].shape)
            np.testing.assert_array_equal(run(z,a,t,8)[1][:,i],p[:,i])
        b=x+rng.normal(size=(18,1))+rng.normal(size=(5,3))[np.arange(18)//4]
        q,r=run(b,a,t,8)
        np.testing.assert_allclose(q[:,0],w[:,0],atol=1.e-12)
        np.testing.assert_allclose(r[0],p[0],atol=1.e-12)
        self.assertGreater(np.max(abs(q[:,1]-w[:,1])),.01)
        np.testing.assert_allclose(w,run(x,a,(t+1)%8,8)[0])
    def test_novel(self):
        a=np.tile([0,1],16)[None]
        x=10*np.eye(2)[a[0]]
        w,p=run(x,a,a,2)
        self.assertTrue((w>=-np.log(2)-1.e-12).all())
        self.assertGreater(w[-1,0],10)
        self.assertLess(p[0,-1,0],-10)
    def test_extreme(self):
        a=np.tile([0,1],24)[None]
        w,p=run(3000*np.eye(2)[a[0]],a,a,2)
        np.testing.assert_allclose(w[-1,0],np.log(.5+.5*6**12))
        self.assertTrue(np.isfinite(p).all())
        with self.assertRaises(ValueError):run(np.ones((4,3)),a,a,2)
if __name__=='__main__':unittest.main()
