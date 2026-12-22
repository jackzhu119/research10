import unittest
import numpy as np
from reference_race import compare,posterior,generate
from native_signal import History,simulate

class RaceTest(unittest.TestCase):
    def test_directions(self):
        n=np.array([3,1,5,5,3,6,2]);d=np.array([1,2,1,2,2,-1,1])
        a=compare(n,d,0,1,5,7)
        self.assertEqual(a['win'],5/7)
        self.assertEqual(a['loss'],1/7)
        self.assertEqual(a['race'],4/7)
        b=compare(n,d,5,1,5,7)
        self.assertEqual(b['factual_known'],0)
    def test_asymmetric_ties(self):
        q=np.array([0,0,0,1],np.int32)
        r=posterior(q,3,0,0)
        self.assertEqual(r['virtual_truth'],.5)
        self.assertEqual(r['virtual_strict_truth'],.625)
        self.assertAlmostEqual(r['virtual_write'],2/3)
    def test_literal(self):
        rng=np.random.default_rng(42)
        x=[rng.normal(size=rng.integers(20,50))+rng.normal() for _ in range(10)]
        for L in [25,101,750]:
            rows=list(generate(x,L,54.6,49))
            for code in range(16):
                h=History(length=L)
                for i,a in enumerate(x):
                    b=0 if i<2 else (code>>(i//2-1))&1
                    if i>=2:
                        j,d,t,e,q=rows[i-2]
                        self.assertEqual(i,j)
                        k=code%len(t)
                        edge,n=simulate(a[:,None],np.array([h.affine()]),49)
                        self.assertEqual(e[k],edge)
                        if edge>0:self.assertEqual(t[k],n)
                    h.observe(b^(i%2),a)
