import unittest
import itertools as it
import numpy as np
from priority_specificity import feasible,fresh,permuted
from priority_assignment import describe


def explicit(g,y,k):
    def recur(j,queue,prev):
        if j==len(g):return True
        if y[j]<0:return any(recur(j+1,queue,l)for l in set(range(k))-set(g[j]))
        for l in queue:
            if l in g[j]and l!=prev:
                return l==y[j]and recur(j+1,[i for i in queue if i!=l],l)
        return recur(j+1,queue,y[j])
    return any(recur(0,queue,-1)for queue in it.permutations(range(k)))


class Removal(unittest.TestCase):
    def test_small(self):
        for g in it.product(it.combinations(range(3),2),repeat=4):
            for y in it.product(*[[-1,*v]for v in g]):
                self.assertEqual(explicit(g,y,3),feasible(g,y,3),(g,y))

    def test_formula(self):
        for n,m in it.product(range(2,8),repeat=2):
            for k in range(min(n,m)+1):
                a=set(range(n))
                b=set(range(k))|set(range(n,n+m-k))
                p,u=fresh(n,m,k)
                t=np.mean([np.mean([j in a for j in b-{i}])for i in a])
                self.assertAlmostEqual(p,t)
                self.assertAlmostEqual(u,.5+.5*(m*t-k)/(m-1))

    def test_permutation(self):
        rng=np.random.default_rng(33)
        g=np.array([rng.permutation(28)[:14]for _ in range(55)])
        y=g[:,3].copy()
        y[[0,8,10,30,51]]=-1
        take=np.flatnonzero(y>=0)
        z=permuted(g,y,np.random.default_rng(14),18)
        a=take[np.random.default_rng(14).random((18,50)).argsort(1)]
        for row,expected in zip(a,z):
            p=np.arange(55);p[take]=row
            np.testing.assert_allclose(describe(g[p],y[p])[0],expected)
