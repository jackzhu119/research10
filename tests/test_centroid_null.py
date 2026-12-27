import unittest
import numpy as np
from centroid_null import kernel,gram,exact_credit,weights,chance


class CentroidNull(unittest.TestCase):
    def test_beta(self):
        r=np.linspace(-1,1,199)
        np.testing.assert_allclose(exact_credit(r,1),.5+np.arcsin(r)/np.pi,atol=2.e-14)
        np.testing.assert_allclose(exact_credit(r,2),.5+.5*r,atol=1.e-14)
        for z in (0,1.00001,-1.001,np.nan):
            with self.assertRaises(ValueError):exact_credit(z,0 if z==0 else 7)

    def test_gram(self):
        rng=np.random.default_rng(123)
        e=np.array([-10,-7,-4,0,2,4,8,11,13])
        t=rng.integers(1,7,12).cumsum()
        for control in (True,False):
            b=kernel(e,control)
            self.assertAlmostEqual(b.sum(),1-float(control))
            z=np.zeros((len(t),t[-1]+len(b)))
            for v,a in zip(z,t):v[a:a+len(b)]=b
            np.testing.assert_allclose(gram(t,b),z@z.T,atol=1.e-15)
            x=rng.standard_normal(z.shape[1])
            a=np.stack([x[t[:,None]+np.arange(i,j)-e[0]].mean(1)for i,j in zip(e,e[1:])],1)
            np.testing.assert_allclose(z@x,a[:,3:].mean(1)-control*a[:,:3].mean(1),atol=1.e-14)

    def test_independent(self):
        y=np.arange(12)%3==1
        w=weights(y,np.arange(12)<6).reshape(2,6)
        np.testing.assert_allclose(chance(np.eye(6),w,np.array([7,10]),np.array([8,11]),7),.5)
        with self.assertRaises(ValueError):chance(np.eye(6),w,np.array([1]),np.array([2]),7)
        with self.assertRaises(ValueError):chance(np.eye(6),w,np.array([1]),np.array([11]),7)
