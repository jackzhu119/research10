import unittest
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from absent_choice import fit,log_distribution


class Absent(unittest.TestCase):
    def test_fit(self):
        rng=np.random.default_rng(751)
        x=rng.normal(size=(41,6,3))
        y=np.eye(7)[rng.integers(0,7,41)]
        b=fit(x,y[:,:-1])
        def obj(w):
            ll=softmax(np.column_stack([w[0]+x@w[1:],np.zeros(len(x))]),axis=1)
            return -(y*np.log(ll)).sum()+.5*np.sum(w[1:]**2)
        a=minimize(obj,np.zeros(4))
        np.testing.assert_allclose(a.x,b,atol=1e-5,rtol=0)
        order=rng.permutation(6)
        np.testing.assert_allclose(fit(x[:,order],y[:,order]),b,atol=1.e-8)
        np.testing.assert_allclose(np.exp(log_distribution(b,x)).sum(1),1.)

    def test_prior(self):
        x=np.zeros((10,4,1));y=np.eye(5)[np.arange(10)%5]
        b=fit(x,y[:,:-1]);np.testing.assert_allclose(b,0.,atol=1e-8)
        for a in [np.zeros((10,4)),np.ones((10,4)),y[:4,:4]]:
            with self.assertRaises(ValueError):fit(x,a)
        with self.assertRaises(ValueError):log_distribution([1,2,3],x)
