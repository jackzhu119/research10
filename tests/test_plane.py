from itertools import product
from unittest import TestCase
import numpy as np
from plane import directions,basis,contains
from inverse_simulation import generate
from inverse_projection import score

class FiniteBasis(TestCase):
    def test_brute(self):
        rng=np.random.default_rng(593)
        for i in range(20):
            w=rng.integers(-1,2,size=(2,5))
            if np.linalg.matrix_rank(w)<2:continue
            d=directions(w)
            all_rows=set(tuple(v) for v in product([-1,0,1],repeat=5) if any(v) and np.linalg.matrix_rank(np.vstack([w,v]))==2)
            self.assertEqual(all_rows,set(map(tuple,np.vstack([d,-d]))))
            self.assertTrue(contains(d[:2],w))
            rot=rng.permutation(5)
            self.assertTrue(contains(w[:,rot],d[:,rot]))
    def test_basis_not_known(self):
        w=np.array([[1,-1,1,0,0,0],[0,0,0,1,1,-1]])
        r=np.stack([w.sum(0),w[0]-w[1]])
        _,_,cases=generate(1,True,blocks=4)
        x,q=basis(cases['stepped'],w)
        y,p=basis(cases['stepped'],r)
        self.assertEqual(q['choices'],12)
        self.assertAlmostEqual(q['best'],p['best'])
        self.assertTrue(contains(w,x) and contains(x,y))
        self.assertIsNone(directions(np.stack([w[0],-w[0]])))
