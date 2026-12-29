import unittest
import numpy as np
from negative_likelihood import likelihood,min_margin,winner,compare
from unlit_windows import eligibility


class Profile(unittest.TestCase):
    def test_profile(self):
        r=np.random.default_rng(605)
        for n,m in [(1,3),(4,2),(7,7),(10,0)]:
            x=r.normal(size=n+m)
            count=np.array([[0,n],[m,0]])
            total=np.array([[0,x[:n].sum()],[x[n:].sum(),0]])
            q=likelihood(count,total)
            ori=np.r_[np.ones(n),-np.ones(m)]
            d=1.47
            def p(direction):
                e=x-.5*d*direction
                return -np.sum((e-e.mean())**2)/(2*d)
            self.assertAlmostEqual(q[0,1],p(ori)-p(-ori))
            np.testing.assert_allclose(q,likelihood(count,total+6*count),atol=1.e-13)
            self.assertTrue(np.array_equal(q,-q.T))

    def test_reduction(self):
        v=np.array([[1,1,0],[.2,1,.3],[3,3,3]])
        np.testing.assert_allclose(winner(v),winner(min_margin(v,np.zeros((3,3)))))
        z=np.array([[0,2,-2],[-2,0,2],[2,-2,0]])
        self.assertTrue(np.isclose(winner(min_margin(v[-1],z)),1/3).all())

    def test_timing(self):
        x=np.arange(36)
        a=np.tile(np.vstack([np.equal.outer(np.arange(6),x//6),np.equal.outer(np.arange(6),x%6)]),(2,1))
        t=np.arange(24)*64
        b,f=eligibility(a[None],t[None],256)
        s=np.cos(t);z=np.sin(t)
        u,n=compare(a,t,256,12,b[0],f[0],s,z)
        self.assertEqual(u.shape,(2,1,2,36))
        self.assertGreater(n.sum(),0)
        np.testing.assert_array_equal(u[-1,0,0],winner(s@a))
        f[0,0,0]=True
        with self.assertRaises(ValueError):compare(a,t,256,12,b[0],f[0],s,z)

    def test_contamination(self):
        a=np.tile(np.eye(3),(4,1))
        x=np.arange(len(a));b=np.zeros_like(a,bool);f=b.copy()
        b[1,0]=True
        with self.assertRaises(ValueError):compare(a,x*100,1000,3,b,f,x,x)
