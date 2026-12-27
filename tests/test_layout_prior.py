import unittest
from itertools import combinations
import numpy as np
from layout_prior import count,inclusion,uniform,top_recall,prior_scores,unordered


class FixedCountRank(unittest.TestCase):
    def test_every_combination(self):
        rng=np.random.default_rng(540)
        for n in range(1,11):
            for k in range(1,n+1):
                for d in range(1,6):
                    sets=[j for j in combinations(range(n),k)if np.all(np.diff(j)>=d)]
                    self.assertEqual(len(sets),count(n,k,d))
                    if not len(sets):
                        with self.assertRaises(ValueError):inclusion(np.zeros(n),k,d)
                        continue
                    binary=np.zeros((len(sets),n))
                    for r,z in enumerate(sets):binary[r,list(z)]=1
                    np.testing.assert_array_equal(uniform(n,k,d),binary.mean(0))
                    x=rng.normal(size=n)*3
                    a=np.exp(binary@x)
                    b=(a@binary)/a.sum()
                    np.testing.assert_allclose(np.exp(inclusion(x,k,d)),b,atol=2.e-13)
                    np.testing.assert_allclose(np.exp(inclusion(x+435,k,d)),b,atol=2.e-13)

    def test_permutation_and_ties(self):
        rng=np.random.default_rng(530)
        x=rng.normal(size=300);g=np.repeat(np.arange(3),100);t=np.arange(300)
        p=rng.permutation(len(x))
        a,k=unordered(x[p],g[p],t[p])
        np.testing.assert_array_equal(a[np.argsort(p)],np.concatenate([prior_scores(v)for v in x.reshape(-1,100)]))
        self.assertTrue(k.all())
        y=np.array([1,0,0,1,1,1],bool)
        self.assertAlmostEqual(top_recall([3,3,1,3,2,3],y,3),.5625)
        self.assertAlmostEqual(top_recall(np.ones(6),y,4),4/6)
        r,z=unordered(x,np.arange(len(x)),t)
        self.assertFalse(z.any())
        np.testing.assert_array_equal(np.argsort(x),np.argsort(r[:,2]))

    def test_probability(self):
        a=prior_scores(np.zeros(100))
        np.testing.assert_allclose(np.exp(a).sum(0),[4]*4,atol=2.e-14)
        self.assertTrue((np.exp(a[np.r_[0:10,90:100]])==0).all())
        self.assertEqual(np.exp(a[10,1]),np.exp(a[89,1]))
        with self.assertRaises(ValueError):prior_scores(np.arange(10))
