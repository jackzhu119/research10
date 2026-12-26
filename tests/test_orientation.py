import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from itertools import permutations,product
import numpy as np
from orientation import *

class TestOrientation(unittest.TestCase):
    def test_noiseless(self):
        rng=np.random.default_rng(2026)
        p=4;h=rng.normal(size=p);W=rng.normal(size=(p,p));W=W@W.T
        for k in range(2,6):
            off=(rng.normal(size=(k,1,p))+rng.normal(size=(1,k,p))).reshape(k*k,p)
            c,d=mass(k)
            for pi in permutations(range(k)):
                y=off+geometry(k,pi)[:,None]*h
                m=interaction([np.tile(x,(3+i%3,1))for i,x in enumerate(y)],W)
                np.testing.assert_allclose(m.power,c*np.outer(h,h),atol=1.e-12)
                np.testing.assert_allclose(m.vector,d*(h@W@h)*h,atol=1.e-12)
                if k==2:np.testing.assert_allclose(geometry(k,pi),-geometry(k,pi[::-1]))
    def test_distinct(self):
        rng=np.random.default_rng(222)
        k=3;L=Lmat(k);c=[rng.normal(size=(3+i%2,2))for i in range(k*k)]
        W=np.array([[1.,.5],[.5,2.]])
        m=interaction(c,W)
        p=np.zeros_like(m.power);q=np.zeros_like(m.vector)
        for i,j in product(range(k*k),repeat=2):
            if i==j:
                p+=L[i,j]*np.mean([np.outer(x,y)for x,y in permutations(c[i],2)],0)
            else:p+=L[i,j]*np.outer(c[i].mean(0),c[j].mean(0))
        for i,j,l in product(range(k*k),repeat=3):
            w=(L[:,i]*L[:,j]*L[:,l]).sum()
            z=[x*(y@W@t) for a,x in enumerate(c[i])for b,y in enumerate(c[j])for d,t in enumerate(c[l])if len({(i,a),(j,b),(l,d)})==3]
            q+=w*np.mean(z,0)
        np.testing.assert_allclose(m.vector,q,atol=1.e-12)
        np.testing.assert_allclose(m.power,p,atol=1.e-12)
    def test_scalar(self):
        rng=np.random.default_rng(230)
        c=rng.normal(size=(25,7,3));w=rng.normal(size=3)
        m=interaction(c,np.outer(w,w));s=scalar(c@w)
        for f in ('power','raw_power'):self.assertAlmostEqual(w@getattr(m,f)@w,getattr(s,f))
        for f in ('vector','raw_vector'):self.assertAlmostEqual(w@getattr(m,f),getattr(s,f))
        g=(rng.normal(size=(5,1,3))+rng.normal(size=(1,5,3))).reshape(25,1,3)
        a=interaction(c+g,np.outer(w,w))
        np.testing.assert_allclose(m.vector,a.vector,atol=1.e-12)
        np.testing.assert_allclose(m.power,a.power,atol=1.e-12)
        with self.assertRaises(ValueError):scalar((c@w)[:,:2])
        with self.assertRaises(ValueError):interaction(c[:,:1])
if __name__=='__main__':unittest.main()
