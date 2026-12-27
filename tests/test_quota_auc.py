import unittest
from itertools import product,permutations
import numpy as np
from chain_phases import matches
from quota_auc import ceiling,expected,inductive,fit,components
from pool_quota import coarse


class GroupBalance(unittest.TestCase):
    def test_whole_bag(self):
        x=np.random.default_rng(18).normal(size=(86,3))
        a=np.stack([x[i:i+16]for i in [0,2,4,5,8,11,29,34,39,44,50]])
        a=(a-a.mean(1,keepdims=True)).astype('float32')
        b=matches(a)
        for size in [1,4,12]:
            np.testing.assert_array_equal(coarse(a,size),b)

    def test_all_counts(self):
        c=0
        for p in product(range(3),repeat=3):
            for q in product(range(3),repeat=3):
                if min(sum(p),sum(q))==0:continue
                best=max(sum(p[i]*q[j]*(1 if a[i]>a[j]else .5 if i==j else 0)
                         for i in range(3)for j in range(3))for a in permutations(range(3)))
                self.assertAlmostEqual(ceiling(p,q),best/(sum(p)*sum(q)))
                c+=1
        self.assertEqual(c,676)

    def test_expectation(self):
        for G,n,k in [(1,3,1),(2,3,1),(2,3,2),(3,3,1),(2,4,2)]:
            for h in (.2,.5,1.):
                pairs=correct=0.
                for opt in product((0,1),repeat=G*n):
                    held=np.array(opt).reshape(G,n)
                    a=held[:,:k].sum(1);b=held[:,k:].sum(1)
                    if a.sum()*b.sum()==0:continue
                    w=h**sum(opt)*(1-h)**(G*n-sum(opt))
                    mass=w*a.sum()*b.sum()
                    correct+=ceiling(a,b)*mass;pairs+=mass
                self.assertAlmostEqual(expected(G,n,k,h),correct/pairs)

    def test_train_dedupe(self):
        y=np.array([0,1,0,1,0],bool)
        a=np.array([[0,2],[2,3]])
        b=np.array([[0,0],[2,0],[1,0],[1,1],[4,2]])
        s,z=inductive(y,a,b,4,6,2)
        np.testing.assert_allclose(s,[0,1/5,2/5,2/6]);self.assertFalse(z.any())
        x=np.array([[i,i+1]for i in range(5)])
        g=components(6,x)
        y=np.array([1,0,0,1,0,0],bool)
        u,b=fit(y,x,g,np.array([0,1,1,0,1,1]),6,2)
        np.testing.assert_array_equal(u[:,1],y)
        self.assertFalse(b.any())
