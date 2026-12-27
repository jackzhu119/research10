import unittest
import numpy as np
from scipy.optimize import nnls
from clockless_order import unit,cone,scores,route


class Clockless(unittest.TestCase):
    def test_scalar_oracle(self):
        g=np.random.default_rng(510)
        for _ in range(100):
            q=unit(g.normal(size=(3,12,3)))
            a,b=q[1:]@q[0]
            value=cone(np.array([[a]]),np.array([[b]]),np.array([[q[1]@q[2]]]))
            _,norm=nnls(q[1:].T,q[0])
            self.assertAlmostEqual(value.item(),1-norm**2,places=12)
        for a,b,s,expected in [(.3,.3,1,.09),(-.2,.2,-1,.04),(-.1,-.9,0,0),(0,0,0,0)]:
            self.assertAlmostEqual(cone(np.array([a],float),np.array([b],float),np.array([s],float)).item(),expected)

    def test_symmetries(self):
        g=np.random.default_rng(13)
        for n in [13,16]:
            x=g.normal(size=(14,n,5))
            y=scores(x)
            np.testing.assert_allclose(scores(x[:,::-1]),y.T,rtol=1.e-12,atol=1.e-12)
            ix=g.permutation(len(x))
            shifted=x*g.uniform(.5,1.5,(len(x),1,1))+g.normal(size=(len(x),1,5))
            np.testing.assert_allclose(scores(shifted[ix]),y[ix][:,ix],rtol=1.e-12,atol=1.e-12)

    def test_overlap(self):
        rng=np.random.default_rng(510)
        f=rng.normal(size=(180,8))
        p=rng.permutation(21)
        x=f[4*p[:,None]+np.arange(16)]
        start,h,s=route(x)
        np.testing.assert_equal(p[h],np.arange(21))
        self.assertEqual(p[start],0)
        np.testing.assert_equal(p[s[h[:-1]]],np.arange(1,21))
        np.testing.assert_allclose(scores(x)[h[:-1],h[1:]],11,atol=1.e-12)
        with self.assertRaises(ValueError):route(x[:,:3])

    def test_grid_against_direct_cone(self):
        x=np.random.default_rng(55).normal(size=(4,12,4))
        def fit(query,v,w):
            y,l,r=unit(np.stack((query,v,w)))
            return 1-nnls(np.stack((l,r),1),y)[1]**2
        expected=scores(x)
        for i,a in enumerate(x):
            for j,b in enumerate(x):
                vals=[]
                for lag in range(1,7):
                    m=12-lag
                    u,v=a[lag:],b[:-lag]
                    q,r=unit(np.stack([u,v]))
                    vals.append((m-1)*max(q@r,0)**2)
                    if lag>1:
                        vals.append((m-1)*(fit(u,v,b[1:1+m])+fit(v,u,a[lag-1:-1]))/2)
                self.assertAlmostEqual(max(vals),expected[i,j],places=11)
