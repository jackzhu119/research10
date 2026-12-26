import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from hidden_moment import *

class HiddenMoment(unittest.TestCase):
    def test_impossible_dictionary(self):
        # All ordered pair differences are distinct, but a uniform choice
        # has projected temporal second moment M/(m-1), i.e., white noise.
        for n in range(3,8):
            x=pairs(np.eye(n))
            self.assertEqual(len(np.unique(np.vstack((x,-x)),axis=0)),n*(n-1))
            g=np.zeros(n)
            np.testing.assert_allclose(x.T@x/(2*len(x)),center(g)/(n-1))
            m=certificate(x,g)
            self.assertLess(m.hi,1.e-10)
    def test_one(self):
        # No residual dimension at n=4. At n=5 it is two, and a
        # rank-one dictionary has a simple closed-form certificate.
        four=certificate(np.array([[1.,-1,0,0]]),np.ones(4))
        self.assertEqual(four.rank,6)
        self.assertLess(four.hi,1.e-12)
        a=np.array([1.,-1,0,0,0])
        g=np.ones(5)
        c=certificate(a[None],g)
        self.assertGreater(c.lo,0)
        np.testing.assert_allclose(c.hi,c.lo)
        K=np.array([[0,-1,1,0,0],[-1,0,1,0,0],[1,1,0,-1,-1],[0,0,-1,0,1],[0,0,-1,1,0]])
        np.testing.assert_allclose(c.lo,1/np.sqrt(12))
        np.testing.assert_allclose(c.kernel,K/np.sqrt(12),atol=1.e-12)
    def test_zero(self):
        g=np.array([1,1,2,2])
        self.assertEqual(certificate(g[None],g).hi,0)
    def test_mix(self):
        rng=np.random.default_rng(287)
        for k in [2,6,20]:
            v=rng.normal(size=(k,11))
            g=np.arange(11)%2
            c=certificate(v,g)
            self.assertGreaterEqual(c.lo,c.pooled_lo-1.e-10)
            self.assertLess(c.gap,1.e-7)
            self.assertLess(c.err,1.e-10)
            self.assertGreater(c.lo,0.)
            # Invariant to representation of the candidate rays.
            v2=v*((-1.)**np.arange(k)[:,None])*np.arange(1,k+1)[:,None]+g[None]
            np.testing.assert_allclose(c.kernel,certificate(v2,g).kernel,atol=1.e-7)
    def test_finite_law(self):
        # A finite zero-mean law with different diagonal variances in
        # each feature, and nonsymmetric lagged cross-feature covariance.
        m=6;g=np.zeros(m);h=np.array([.2,-2.5,1.])
        x=np.array([[1,-1,0,-1,1,0],[1,0,-1,0,1,-1.]])
        c=certificate(x,g)
        self.assertGreater(c.lo,0)
        rng=np.random.default_rng(80)
        for d in x:
            base=d[:,None]*h+100
            w=np.sqrt(2*m+1)*np.eye(2*m+1)
            effects=w[:,:m,None]*rng.normal(size=(m,3))
            effects+=w[:,m:-1,None]*np.array([1.5,1.,4.])+w[:,m+1:,None]*np.array([1.,3.,.7])
            w=np.concatenate([effects,-effects])+base
            y=(w.transpose(0,2,1)@c.kernel@w).mean(0)
            np.testing.assert_allclose(y,(d@c.kernel@d)*np.outer(h,h),atol=1.e-9)
            self.assertGreater(d@c.kernel@d,0)
    def test_false_signal(self):
        x=np.array([[1,1,-1,0,0,-1.]])
        c=certificate(x,np.zeros(6))
        # Arbitrary nonstationary colored noise can always emulate a code.
        w=np.vstack([x,-x])
        self.assertGreater((w@c.kernel*w).sum(1).mean(),0)
if __name__=='__main__':unittest.main()
