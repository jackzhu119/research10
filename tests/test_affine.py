import numpy as np
from itertools import product
from unittest import TestCase
from unsigned_affine import magnitude,signed

class Magnitudes(TestCase):
    def test_enumeration(self):
        r=np.random.default_rng(6200)
        x=r.normal(size=(3,3,2))
        y=abs(r.normal(size=x.shape))
        for mode in [False,True]:
            loss=magnitude(x,y,mode)[2];best=np.full(len(x),np.inf)
            for alt in product(range(2 if mode else 1),repeat=x.shape[1]):
                v=np.where(np.array(alt)[None,:,None],y[:,:,::-1],y)
                for signs in product([-1,1],repeat=6):
                    best=np.minimum(best,signed(x,v*np.array(signs).reshape(3,2))[2])
            np.testing.assert_allclose(best,loss,atol=1e-11)
    def test_recovery(self):
        r=np.random.default_rng(6300)
        a=r.uniform(.2,3,(100,2));b=r.normal(size=(100,2))
        x=r.normal(size=(100,5,2))
        y=x*a[:,None]+b[:,None]
        swapped=np.where(r.integers(2,size=(len(x),5,1)),y,y[:,:,::-1])
        for v,mode in [(y,False),(swapped,True)]:
            gain,offset,loss=magnitude(x,abs(v),mode)
            np.testing.assert_allclose(a,gain,atol=1e-10)
            np.testing.assert_allclose(b,offset,atol=1e-10)
            self.assertLess(loss.max(),1e-20)
    def test_degenerate(self):
        x=np.ones((1,5,2))
        y=np.arange(10).reshape(x.shape)
        g,b,loss=magnitude(x,y)
        np.testing.assert_array_equal(g,0)
        np.testing.assert_allclose(loss,[80])
        with self.assertRaises(ValueError):magnitude(x,-y)
