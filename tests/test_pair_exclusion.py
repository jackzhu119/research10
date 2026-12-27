from itertools import product
import unittest
import numpy as np
from pair_exclusion import bounds,forecast,purge,overlap


def all_graphs(n):
    for v in product(*[range(i,n)for i in range(n)]):
        if np.any(np.diff(v)<0):continue
        z=np.triu(np.arange(n)[None,:]<=np.array(v)[:,None],1)
        yield z|z.T


def brute(y,a,q):
    n=len(y)
    complete=0;mass=0.;credit=np.zeros(2)
    for labels in product([False,True],repeat=n):
        held=np.array(labels)
        rate=q**held.sum()*(1-q)**(~held).sum()
        safe=~(a@(~held&y))
        touch=np.zeros(n,bool)
        for _ in range(n):
            touch|=a@(~held&(y|touch))
        v=np.stack((safe,~touch)).astype(int)
        p=v[:,held&y];r=v[:,held&~y]
        credit+=rate*((p[:,:,None]>r[:,None,:])+.5*(p[:,:,None]==r[:,None,:])).sum((1,2))
        mass+=rate*p.shape[1]*r.shape[1]
        complete+=rate*(~held&~(a@held)).mean()
    return credit/mass,complete/(1-q)


class PairExclusionTest(unittest.TestCase):
    def test_all_small_interval_graphs(self):
        for n in range(2,6):
            for adj in all_graphs(n):
                for y in list(product([False,True],repeat=n))[1:-1]:
                    z=np.array(y)
                    r=forecast(z,adj)
                    v,c=brute(z,adj,.2)
                    np.testing.assert_allclose([r['direct'],r['chain'],r['keep']],[*v,c],atol=2.e-13,rtol=0)

    def test_purge(self):
        rng=np.random.default_rng(50)
        for n in [5,16,81]:
            a=overlap(np.arange(n),3)
            p=rng.integers(5,size=(35,n))
            k=purge(p,a,5)
            for part,actual in zip(p,k):
                expected=sum(int(np.sum((part!=f)&~(a@(part==f))))for f in range(5))
                self.assertEqual(actual,expected)

    def test_extremes(self):
        for n in [6,23]:
            for start in [1,n//2]:
                z=np.arange(n)<start
                for a in [overlap(np.arange(n),n),overlap(np.arange(n),0)]:
                    r=forecast(z,a)
                    self.assertAlmostEqual(r['direct'],.5)
                    self.assertAlmostEqual(r['chain'],.5)
                r=forecast(z,overlap(np.arange(n),2),1.)
                self.assertEqual(r['chain'],.5)
        s=np.arange(10)
        for h in range(10):
            r=forecast(s==h,overlap(s,2))
            self.assertEqual(r['direct'],.5)
            self.assertEqual(r['chain'],.5)

    def test_reject_invalid_graph(self):
        x=np.zeros((4,4),bool)
        x[0,3]=x[3,0]=True
        with self.assertRaises(ValueError):bounds(x)
        with self.assertRaises(ValueError):forecast(np.ones(4,bool),x)
        with self.assertRaises(ValueError):overlap([2,1,0],1)

    def test_batch(self):
        from pair_exclusion import replay,totals
        from overlap_exclusion import folds
        rng=np.random.default_rng(534)
        for n in (4,18,76):
            t=np.cumsum(rng.integers(1,4,n))
            a=overlap(t,4)
            edges=np.column_stack(np.nonzero(np.triu(a,1)))
            p=rng.integers(5,size=(17,n))
            y=rng.random(n)<.4
            z=replay(y,a,p)
            credit,count=totals(y,p,z)
            for k,u in enumerate(p):
                tmp=~folds(y,edges,u)[:,1:]
                np.testing.assert_array_equal(z[k],tmp)
                positive,negative=np.nonzero(y[:,None]&~y[None,:]&(u[:,None]==u[None,:]))
                self.assertEqual(count[k],len(positive))
                s=tmp[positive];v=tmp[negative]
                np.testing.assert_array_equal(credit[k],((s>v)+.5*(s==v)).sum(0))
                change=y.copy();change[u==1]^=True
                np.testing.assert_array_equal(z[k,u==1],replay(change,a,u)[0,u==1])
