import itertools as it
import unittest
import numpy as np
from overlap_exclusion import folds,probability,predicted,query_edges
from score_held_overlap import stats


def one(adj,y,train,q):
    reached=set(train)&adj[q]
    direct=reached.copy()
    while True:
        extra=(reached.union(*(adj[v]for v in reached))&set(train))-reached
        if not extra:break
        reached|=extra
    return bool(direct),any(y[v]for v in direct),any(y[v]for v in reached)


class Isolated(unittest.TestCase):
    def test_random_graph(self):
        rng=np.random.default_rng(525)
        for _ in range(120):
            n=int(rng.integers(2,32))
            a=rng.random((n,n))<.045
            a=a|a.T
            np.fill_diagonal(a,False)
            e=np.argwhere(np.triu(a))
            y=rng.random(n)<.15
            part=rng.integers(0,5,size=n)
            result=folds(y,e,part)
            adj=[set(np.flatnonzero(z))for z in a]
            for q in range(n):
                train=np.flatnonzero(part!=part[q])
                np.testing.assert_equal(result[q],one(adj,y,train,q))
            y2=y.copy();y2[part==part[0]]=~y2[part==part[0]]
            np.testing.assert_equal(folds(y2,e,part)[part==part[0]],result[part==part[0]])

    def test_exhaustive(self):
        for n in range(2,7):
            for d in it.product([1,2,4],repeat=n-1):
                t=np.cumsum([0,*d])
                y=np.arange(n)==n-1
                adj=[set(np.flatnonzero(abs(t-x)<=3))for x in t]
                target=0.;p=.8
                for bits in it.product([0,1],repeat=n-1):
                    active=np.flatnonzero(bits)+1
                    if one(adj,y,active,0)[2]:
                        target+=p**sum(bits)*(1-p)**(n-1-sum(bits))
                self.assertAlmostEqual(probability(t,3,p),target)
                self.assertAlmostEqual(predicted(t,np.zeros(n),y,3,5)[0],target)

    def test_query(self):
        y=np.array([1,0,0,0,1,0],bool)
        g=np.array([0,0,0,1,1,1])
        k=np.array([0,0,1,0,1,1])
        flag=np.array([0,0,1,1,0,0],bool)
        z=stats(y,flag,k,g,dict(head=np.arange(6.)))
        self.assertEqual(z['fold_component'],.75)
        self.assertEqual(z['inquiry_component'],.5)
        self.assertEqual(z['inquiry_head_joint'],z['inquiry_head'])
        self.assertEqual(z['pooled_component'],.75)
        self.assertRaises(ValueError,query_edges,y,np.empty((0,2),int),np.array([[2,2]]),1)
