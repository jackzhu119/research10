import unittest
import numpy as np
from bipolar_choice import (choose,means,folds,refit,evaluate,temporal_map,unit,selection)
from scipy.stats import rankdata
from scipy.linalg import helmert
from flash_lda import head,moments


class Tests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(36)
        self.x=self.rng.normal(size=(180,4,12))
        self.c=np.repeat(np.arange(10),18)
        self.y=np.tile([1,0,0,0,0,0],30)
        self.x[self.y==1,1,7]+=1.7

    def test_invariants(self):
        x=self.x
        p=folds(self.c)
        e,v,q=choose(x,self.y,self.c,p)
        self.assertEqual(v.shape,(8,6))
        shared=self.rng.normal(size=(len(x),1,12))
        e2,v2,r=choose(x+shared,self.y,self.c,p)
        np.testing.assert_array_equal(e,e2)
        np.testing.assert_allclose(v,v2,atol=1.e-14)
        np.testing.assert_array_equal(q,r)
        j=q.argmax();a=x[:,e[j]];b=a[:,::-1]
        h=refit(a,self.y)
        np.testing.assert_allclose(evaluate(b,refit(b,self.y)),evaluate(a,h))
        np.testing.assert_allclose(evaluate(a+shared,h),evaluate(a,h))
        # Explicit concordance by midranks on one complete plan
        auc=[]
        for i in range(5):
            m=p[0]==i
            y=self.y[m]
            score=evaluate(a[m],refit(a[~m],self.y[~m]))
            n=y.sum()
            auc.append((rankdata(score)[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n)))
        self.assertAlmostEqual(v[0,j],np.mean(auc))

    def test_constraints(self):
        a=self.x
        p=folds(self.c)
        p[0,1]=(p[0,0]+1)%5
        with self.assertRaises(ValueError):choose(a,self.y,self.c,p)
        with self.assertRaises(ValueError):refit(a,self.y)
        with self.assertRaises(ValueError):choose(a,np.zeros(len(a)),self.c)
        with self.assertRaises(ValueError):folds([1,2,3,4])
        with self.assertRaises(ValueError):folds(self.c,run=np.arange(len(a)))
        with self.assertRaises(ValueError):refit(a[:,:2]*np.inf,self.y)
        with self.assertRaises(ValueError):unit(np.ones(12))
        with self.assertRaises(ValueError):temporal_map(a[:1],a[:1])
        with self.assertRaises(ValueError):means(a,128)
        with self.assertRaises(ValueError):means(a,-1)
        with self.assertRaises(ValueError):evaluate(a[:,:2],([1,2],.7))

    def test_bins(self):
        for hz in (128,256,1000):
            a=self.rng.normal(size=(3,4,hz))
            i=(np.arange(hz)*20)//hz
            z=np.stack([a[...,i==j].mean(-1)for j in range(12)],-1)
            np.testing.assert_allclose(means(a,hz),z,atol=1e-14)

    def test_transfer(self):
        b=helmert(12)
        u=np.linalg.qr(self.rng.normal(size=(11,11)))[0]
        r=b.T@u@b
        d=self.rng.normal(size=(10,8,12))
        f=temporal_map(d,d@r)
        np.testing.assert_allclose(f,r,atol=1.e-12,rtol=0)
        np.testing.assert_allclose(unit(d)@f,unit(d@r),atol=1.e-12,rtol=0)
        np.testing.assert_allclose(temporal_map(d@r,d),f.T,atol=1.e-12,rtol=0)


if __name__=='__main__':unittest.main()
