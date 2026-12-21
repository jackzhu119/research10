import unittest
import numpy as np
from itertools import permutations,combinations
from scipy.special import logsumexp
from quota import normalize
from unknown_order import log_M,evidence,replay,all_starts
from translation import center_prefix

class WithoutReplacement(unittest.TestCase):
    def test_averages(self):
        rng=np.random.default_rng(293)
        for k in [2,3]:
            for b in [1,2]:
                v=rng.normal(size=(2,k*b,k))
                assignments=list(set(permutations(list(range(k))*b)))
                expected=logsumexp(np.stack([v[:,np.arange(b*k),h].sum(1) for h in assignments]),axis=0)-np.log(len(assignments))
                np.testing.assert_allclose(log_M(v,b),expected,atol=1.e-12)
    def test_equality_and_invariance(self):
        rng=np.random.default_rng(139)
        for k in [2,3,4,5]:
            x=rng.normal(size=(2*k,k))*3
            idx=list(range(2*k));rows=[]
            for c in combinations(idx,k):rows.append(list(c)+[j for j in idx if j not in c])
            v=x[rows];e=evidence(v)
            self.assertAlmostEqual(np.mean(np.exp(e[:,0])),1.,places=11)
            p=evidence(v+rng.normal(size=(1,1,k))*25+rng.normal(size=(1,2*k,1))*25)
            np.testing.assert_allclose(p[:,0],e[:,0],atol=1.e-10)
            s=np.tile(rng.normal(size=k),(1,2*k,1))
            self.assertAlmostEqual(evidence(s)[0,0],0.,places=12)
    def test_causality_and_history(self):
        rng=np.random.default_rng(3)
        for k in [2,4,5]:
            z=rng.normal(size=(k,11));z-=z.mean(0);g=z@z.T
            x=rng.normal(size=(6*k+1,k))
            pred,experts,final,history=replay(x,g)
            for j in [1,2,2*k,2*k+1,4*k+2]:
                p,e,f,h=replay(x[:j],g)
                for m in pred:np.testing.assert_allclose(pred[m][:j],p[m],atol=1.e-11)
            self.assertEqual(np.max(abs(history[:,:,:2*k])),0.)
            np.testing.assert_allclose(pred['static'][:2*k],pred['invariant'][:2*k])
            u,v=center_prefix(x,g,'previous')
            np.testing.assert_allclose(pred['unary'],u,atol=1.e-12)
            np.testing.assert_allclose(experts[0],v,atol=1.e-12)
            for lp in pred.values():np.testing.assert_allclose(logsumexp(lp,axis=1),0.,atol=1.e-12)
