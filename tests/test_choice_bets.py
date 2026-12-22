from choice_bets import bets,ranks
from choice_types import law
from rank_evidence import log_average
import itertools
import unittest
import numpy as np
class TestConditionalAudit(unittest.TestCase):
    def test_ties(self):
        np.testing.assert_equal(ranks(np.array([[1,1,3],[0,1,2],[1,1,1]],float)),[[.25,.25,1],[0,.5,1],[.5]*3])
    def test_predictable(self):
        y=np.array([3,2,3,2,3,1,3,1,2,2,3,1,3])
        v=np.random.default_rng(324).normal(size=(len(y),5,4))
        v[0,0,:]=np.nan
        for k in range(3):
            for r in [False,True]:
                d=law(y,4,k,r)
                def f(u):return bets(d,u,np.ones(len(y)))
                a=f(v)
                b=v.copy();b[5:]+=np.arange(8)[:,None,None]
                np.testing.assert_equal(a[:,:5],f(b)[:,:5])
                np.testing.assert_equal(f(3+v*2),a)
                self.assertTrue(np.isfinite(a).all() and np.max(abs(a))<=1)
    def test_nonindependent(self):
        # All paths with a given type have exact mean one, including a score
        # depending on history beyond the order of the conditioned law.
        for k in range(2):
            paths={}
            for y in itertools.product(range(2),repeat=6):
                key=(y[:k],tuple(sorted(y[i:i+k+1] for i in range(6-k))))
                d=law(y,2,k)
                x=np.cumsum([0]+list(y[:-1]))%2
                v=np.eye(2)[x][:,None]
                w=bets(d,v,np.ones(len(y)))
                paths.setdefault(key,[]).append(np.exp(log_average(w[:,:,0])))
            for a in paths.values():np.testing.assert_allclose(np.mean(a,axis=0),np.ones(2),atol=1e-12)
if __name__=='__main__':unittest.main()
