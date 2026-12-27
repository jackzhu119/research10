import itertools
import unittest
import numpy as np
from training_runs import profile,scores,stats,counterfactual


class TrainingRunTest(unittest.TestCase):
    def test_exhaustive(self):
        for n in range(2,8):
            a=np.array(list(itertools.product([0,1],repeat=n)))
            y=a[1:-1]
            pi=y.mean(1)
            for p in [0,.5,.8,1]:
                r,contrast,uniform=profile(y,p)
                for k in range(1,n):
                    self.assertAlmostEqual(contrast[y.sum(1)==k].mean(),uniform)
                for h in range(n):
                    out=np.zeros(len(y))
                    for mask in a[a[:,h]==0]:
                        contact=[];t=mask.sum()
                        for step in [1,-1]:
                            j=h+step
                            while 0<=j<n and mask[j]:
                                contact.append(j);j+=step
                        out+=(len(contact)*pi-y[:,contact].sum(1))*p**t*(1-p)**(n-1-t)
                    np.testing.assert_allclose(r[:,h],out,atol=1e-14)

    def test_single_query(self):
        rng=np.random.default_rng(1)
        a,b=counterfactual(96,16,8,rng,50)
        self.assertTrue(np.all(a.reshape(-1,12).sum(1)==2))
        self.assertTrue(np.all(b.sum(1)==16))
        for y in (a,b):
            part=rng.integers(5,size=y.shape[1])
            z=scores(y,part,16)
            for j in range(5):
                t=y.copy()
                t[:,part==j]^=True
                np.testing.assert_array_equal(z[:,part==j],scores(t,part,16)[:,part==j])
            self.assertTrue(0<=stats(y,part,16)['auc']<=1)
            self.assertTrue(np.all(scores(y,np.zeros_like(part),16)==16/96))

    def test_invalid(self):
        for y in ([1,1],[0,0],[.1,1]):
            with self.assertRaises(ValueError):profile(y)
        with self.assertRaises(ValueError):scores([0,.2],[0,1],1)
        with self.assertRaises(ValueError):stats([0,1,1],[2,3,5],1)
