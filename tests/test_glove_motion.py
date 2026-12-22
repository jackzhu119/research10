import unittest
import numpy as np
from glove_motion import S,endpoints,movement
class Shift(unittest.TestCase):
    def test_continuum(self):
        rng=np.random.default_rng(266)
        for b in [0,1,5,6]:
            for n in [0,1,5,50,200]:
                l=rng.integers(-10,8,n);r=l+rng.integers(1,10,n);v=rng.normal(size=(n,4))
                t,s=endpoints(l,r,v,b)
                np.testing.assert_array_equal(t[1:],np.unique(np.r_[l,r])[(np.unique(np.r_[l,r])>=-b)&(np.unique(np.r_[l,r])<b)])
                for d in np.arange(-b,b+.2,.5):
                    expected=v[(l<d)&(d<=r)].sum(0)
                    np.testing.assert_allclose(expected,s[np.searchsorted(t[1:],d,side='left')],atol=1.e-12)
    def test_gap(self):
        p=np.array([-8,0,1,1.5,2,2.5,3,3.5,4,5,8,9])*S
        v=np.ones((len(p)-1,3))
        l,r,x,mid,low,high=movement(p[:-1],p[1:],v,0,S)
        for d in np.linspace(-1,1,101)*S:
            k=np.sum((p[:-1]>=2*S+d)&(p[1:]<5*S+d))
            self.assertEqual(k,np.sum((l<d)&(d<=r)))
            self.assertTrue((low<=k).all() and (k<=high).all())
        self.assertEqual(mid[0],4)
