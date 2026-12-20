from unittest import TestCase
import numpy as np
from speed_affine import evaluate,lift,fit

class Speed(TestCase):
    def test_affine(self):
        r=np.random.default_rng(63)
        for k in range(40):
            x=r.normal(size=(5,2))
            g=r.uniform(.5,2,2)
            b=r.normal(size=2)
            v=x*g+b
            q=np.linalg.qr(r.normal(size=(2,2)))[0]
            speed=np.linalg.norm(v@q,axis=1)
            c,p,rank,_=lift(x,speed)
            self.assertEqual(rank,5)
            np.testing.assert_allclose(c[-1],b@b,atol=1.e-9)
            np.testing.assert_allclose(p,np.r_[g,b],atol=1.e-9)
            u,w,z=fit(x,speed)
            np.testing.assert_allclose(u,g,atol=1.e-8)
            np.testing.assert_allclose(w,b,atol=1.e-8)
            self.assertTrue(z['converged'])
    def test_differential(self):
        r=np.random.default_rng(631)
        z=r.normal(size=(5,2));p=r.normal(size=4)
        h=1.e-6
        y,a=evaluate(z,p)
        for row in np.eye(4):
            df=(evaluate(z,p+row*h)[0]-evaluate(z,p-row*h)[0])/(2*h)
            np.testing.assert_allclose(df,a@row,atol=1.e-8)
    def test_zero(self):
        x=np.ones((5,2))
        a,b,z=fit(x,np.zeros(5))
        self.assertLess(z['rank'],5)
        np.testing.assert_allclose(a*x+b,0,atol=1e-10)
