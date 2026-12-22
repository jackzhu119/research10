from replay_permanent import *
from itertools import permutations
import unittest

def brute(a,v):
    n=len(a);idx=np.array(list(permutations(range(n))))
    b=a[np.arange(n),idx].prod(1);b=b/b.sum()
    p=[];log=[]
    for j in range(n):
        p.append(np.bincount(idx[:,j],weights=b,minlength=n))
        b*=v[j,idx[:,j]]
        log.append(np.log(b.sum()));b=b/b.sum()
    return np.array(p),np.array(log)
class Replay(unittest.TestCase):
    def test_sweep(self):
        g=np.random.default_rng(274)
        for n in range(1,8):
            a=g.exponential(size=(n,n));v=g.uniform(size=a.shape)
            p,h=sweep(a,v)
            q,k=brute(a,v)
            np.testing.assert_allclose(p,q,rtol=1.e-12,atol=1.e-14)
            np.testing.assert_allclose(h,k,rtol=1.e-12,atol=1.e-14)
            s=np.exp(g.uniform(-5.,5.,size=(n,1)))
            b,l=sweep(a*s,v/s)
            np.testing.assert_allclose(p,b,rtol=1.e-12)
            np.testing.assert_allclose(h-np.log(s[:,0]),l,atol=1.e-12)
    def test_future(self):
        g=np.random.default_rng(274)
        y=g.uniform(size=(2,3,5,5))
        def run(z):
            x=[assignments(z,rule=k)for k in ['replay','redraw','slots','phase']]
            return [a[0].reshape(2,-1,5)for a in x+[mixed(*x[:2])]]
        base=run(y)
        for i in range(15):
            b=y.copy();b.reshape(2,15,5)[:,i:]=g.random((2,15-i,5))
            for p,q in zip(base,run(b)):np.testing.assert_array_equal(p[:,:i+1],q[:,:i+1])
    def test_chain(self):
        g=np.random.default_rng(275);x=g.lognormal(size=(2,3,5,5))
        for k in ['replay','phase','redraw']:
            p,h=assignments(x,rule=k)
            for i in range(2):
                a=np.ones((5,5))
                for j in range(3):
                    if k=='phase':a=np.roll(a,-1,0)
                    q,v=brute(a,x[i,j])
                    np.testing.assert_allclose(q,p[i,j])
                    np.testing.assert_allclose(v,h[i,j],atol=1.e-12)
                    if k!='redraw':a*=x[i,j]
    def test_structural(self):
        a=np.ones((6,6));p,l=sweep(a,np.eye(6))
        np.testing.assert_allclose(p,np.triu(a)/np.arange(6,0,-1)[:,None])
        with self.assertRaises(ArithmeticError):sweep(a,a*np.array([1,0,0,0,0,0]))
        with self.assertRaises(ValueError):sweep(a,-a)
        with self.assertRaises(ValueError):sweep(a,a[:4])
        with self.assertRaises(ValueError):sweep(a,a*0.)
    def test_marginal_symmetry(self):
        y=np.random.default_rng(277).random((2,4,12,4,1))*np.ones(3)
        p,l=assignments(y.reshape(2,4,12,12))
        np.testing.assert_allclose(p.reshape(y.shape).sum(-2),1./3,atol=1.e-13,rtol=0.)
