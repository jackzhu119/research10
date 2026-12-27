import unittest
from itertools import product,permutations
import numpy as np
from reciprocal_auc import reciprocal,certify,fixed_auc,best_rank,audit


class Symmetry(unittest.TestCase):
    def test_necessity_and_sufficient_all_binary_three(self):
        # Independent exhaustive check, including within-state ties.
        ranks=list(permutations(range(3)))
        for edge in product([0,1],repeat=6):
            w=np.eye(3)
            w[~np.eye(3,dtype=bool)]=edge
            a=np.array([fixed_auc(w,u)for u in ranks])
            self.assertEqual(np.all(a==.5),np.array_equal(w,w.T))
            opt=best_rank(w)
            self.assertAlmostEqual(opt,a.max())
            v,g,r=reciprocal(w)
            np.testing.assert_allclose(w*g,v)
            self.assertTrue(all(fixed_auc(v,u)==.5 for u in product([0,1],repeat=3)))
            self.assertLessEqual(opt,1-.5*r+1.e-13)
            self.assertEqual(certify(w)is None,abs(opt-(1-.5*r))>1.e-13)
            candidates=[sum(q)for q in product(*[range(m+1)for m in edge])
                        if q[0]==q[2]and q[1]==q[4]and q[3]==q[5]]
            self.assertEqual(v.sum()-3,max(candidates))

    def test_closed_form(self):
        rng=np.random.default_rng(498)
        for k,q in [(5,1),(7,2),(11,2),(8,5)]:
            y=np.stack([rng.permutation(k)<q for _ in range(32)])
            probs=y.mean(0)
            x=audit([(b,np.arange(k),dict(rank=probs))for b in y],solve=True)
            term=np.triu(abs(probs[:,None]-probs[None,:]),1).sum()
            self.assertAlmostEqual(x['maximum'],.5+term/(2*q*(k-q)))
            self.assertAlmostEqual(x['maximum'],x['raw']['rank'])
            self.assertAlmostEqual(x['balanced']['rank'],.5)
            self.assertAlmostEqual(x['retained'],2*(1-x['maximum']))

    def test_null_support(self):
        x=audit([([1,0,0],[0,1,1],dict(s=[2,1,1]))])
        self.assertEqual(x['retained'],0)
        self.assertIsNone(x['balanced']['s'])
        self.assertEqual(x['maximum'],1)
        bad=np.array([[0,1,0],[0,0,1],[1,0,0]])
        self.assertAlmostEqual(best_rank(bad),2/3)
        self.assertIsNone(certify(bad))

    def test_fractional(self):
        x=audit([([1,0],['a','b'],dict(only=[1,0],dynamic=[1,0])),
                 ([0,1,0],['a','b','b'],dict(only=[1,0,0],dynamic=[0,1,0]))])
        self.assertAlmostEqual(x['retained'],.75)
        self.assertAlmostEqual(x['raw']['only'],.625)
        self.assertAlmostEqual(x['balanced']['only'],.5)
        self.assertEqual(x['balanced']['dynamic'],1)
        for cases in [[],[([1,1],[1,0],{})],[([0,1],[0],{})],[([1,0],[1,0],dict(score=[1,np.nan]))]]:
            with self.assertRaises(ValueError):audit(cases)

if __name__=='__main__':unittest.main()
