import unittest
import numpy as np
from reachability import clocks,vertical,witness

def integrate(p,mu,sd):
    state=np.zeros(2)
    for t,(l,r) in enumerate(p,1):
        raw=np.array([r-l,-r-l])
        state=np.clip(state+(raw-mu)/(sd*75),-.45,.45)
        a=abs(state)
        for j in range(2):
            # Independent distance to the nearest rectangle, allowing arithmetic noise on its arc.
            dist=np.linalg.norm(np.maximum([.42-a[j],a[1-j]-.25],0.))
            if dist<=.05+1.e-10:return 1+2*j+int(state[j]<0),t
    return 0,0
class TestClocks(unittest.TestCase):
    def test_zero_and_scalar(self):
        c=clocks([[0,0]],[[1.,1.]])
        np.testing.assert_equal(c.lower,[[152,152,152,1]])
        np.testing.assert_equal(c.lower,c.upper)
        np.testing.assert_equal(vertical([0.,-1.,-1.],[1.,1.,2.]),[[152,1],[28,1],[56,1]])
        with self.assertRaises(ValueError):clocks([[2.,-1.]],[[1.,1.]])
    def test_scale_and_exchange(self):
        rng=np.random.default_rng(93);n=800
        mu=np.c_[rng.uniform(-1,1,n),-np.ones(n)]
        sd=rng.lognormal(0.,2.,(n,2));g=rng.lognormal(0.,3.,(n,1))
        a=clocks(mu,sd);b=clocks(mu*g,sd*g);c=clocks(mu*[-1.,1.],sd)
        for term in ('lower','upper','straight'):
            np.testing.assert_equal(getattr(a,term),getattr(b,term))
            np.testing.assert_equal(getattr(a,term)[:,[1,0,2,3]],getattr(c,term))
        self.assertGreater((a.upper<a.straight).sum(),0)
    def test_upper_and_lower(self):
        rng=np.random.default_rng(930)
        for i in range(250):
            mu=np.array([rng.uniform(-1,1),-1.])
            sd=rng.lognormal(0,1.4,2)
            q=clocks(mu[None],sd[None],100)
            for k in [1,2,3,4]:
                s=witness(mu,sd,k,100)
                if s is None:
                    self.assertEqual(q.upper[0,k-1],101);continue
                self.assertTrue((s>=0.).all())
                side,t=integrate(s,mu,sd)
                self.assertEqual(side,k)
                self.assertGreaterEqual(t,q.lower[0,k-1])
                self.assertLessEqual(t,q.upper[0,k-1])
            for v in (rng.lognormal(0,3,(100,2)),np.zeros((100,2)),rng.exponential(1,(100,2))):
                side,n=integrate(v,mu,sd)
                if side:self.assertGreaterEqual(n,q.lower[0,side-1])
