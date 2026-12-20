import unittest
import numpy as np
from quantized_memory import candidates,constraints,profile,Feasible
from startup_moments import Buffer,location_scale,entry

class Tests(unittest.TestCase):
    def test_zero_and_negative(self):
        q=np.array([[0.,1.,-1.],[.5,2.,-2.]])
        l,h=constraints(q,np.array([0.,1.]))
        np.testing.assert_array_equal(l,[0.,0.,0.])
        np.testing.assert_array_equal(h,[4.,1.,0.])
        l,h=constraints(q,np.array([2.,1.]))
        self.assertLess(h[0],l[0])
    def test_direct_and_unbounded(self):
        v=np.array([2.,-1.,3.,4.5])
        n=np.arange(2,100)
        z=candidates(v,n)
        for i,k in enumerate(n):
            np.testing.assert_allclose(z[:,i],entry(v[-k:],k)[[1,0,4]])
        self.assertEqual(Feasible(2,np.array([0.,2.,4.,6.]),np.array([-1.,2.,0.,9.])).format(),'3 5+')
    def test_recovery(self):
        rng=np.random.default_rng(81)
        x=list(rng.normal(size=(16,15)))
        y=[1,2]*8
        for m in [17,10000]:
            b=Buffer(m);pos=[];g=38.25
            for j,(a,k) in enumerate(zip(x,y,strict=True)):
                if j:
                    mu,sd=location_scale(b.mean())
                    p=np.floor(2047.5+g*np.cumsum((a-mu[1])/sd[1]))
                else:p=np.full(len(a),2047)
                pos.append(p)
                b.update(k,a)
            steps,z=profile(x,y,pos)
            self.assertEqual(steps,15*13)
            self.assertTrue(z['pending'].contains(m,g))
            if m==17:self.assertEqual(z['pending'].format(),'17')
            else:
                self.assertEqual(z['pending'].tail(),121)
                self.assertEqual(z['pending'].format(),'117 119+')
            self.assertEqual(z['ordinary'].format(),'empty')
            if m>121:self.assertTrue(z['pending'].contains(m*10,g))
