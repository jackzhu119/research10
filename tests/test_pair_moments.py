import unittest
import numpy as np
from pair_moments import moments,predict,decompose

class MomentTests(unittest.TestCase):
    def test_orientation_and_confound(self):
        rng=np.random.default_rng(417)
        d=np.array([1.,.3]);b=np.array([4.,2.])
        x=b+d+rng.normal(size=(60000,2))*[1.,.8]
        y=b-d+rng.normal(size=(60000,2))*[2.,.2]
        i=rng.random(len(x))<.32
        x[i],y[i]=y[i],x[i]
        mu,_,B=moments(x,y)
        np.testing.assert_allclose(mu,b,atol=.02)
        np.testing.assert_allclose(B,np.outer(d,d),atol=.03)
        np.testing.assert_allclose(B,moments(y,x)[2])
        drift=rng.normal(size=x.shape)
        np.testing.assert_allclose(moments(x+drift,y+drift)[2],B-np.eye(2),atol=.03)
    def test_causal(self):
        v=np.random.default_rng(288).normal(size=(21,4))
        w=np.ones(4)
        result,slot=predict(v,w,[np.arange(11),np.arange(11,21)])
        for i in range(len(v)):
            g=[np.arange(min(i+1,11))]
            if i>=11:g.append(np.arange(11,i+1))
            h,t=predict(v[:i+1],w,g)
            for name in h:self.assertAlmostEqual(result[name][i],h[name][-1],places=10)
        odd=slot%2==1
        np.testing.assert_array_equal(result['pair'][odd],result['center'][odd])
        np.testing.assert_array_equal(result['single'][~odd],result['pair'][~odd])
        with self.assertRaises(ValueError):predict(v,w,[np.arange(21)[::-1]])
    def test_reconstruct(self):
        x=np.random.default_rng(0).normal(size=(23,4))
        h=np.cumsum(x,1)/np.arange(1,5)
        np.testing.assert_allclose(decompose('ea_mdm',h)[0],x,atol=1.e-14)
        with self.assertRaises(ValueError):moments(x[:1],x[:1])
