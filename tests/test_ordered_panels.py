import unittest
from itertools import product, permutations
import numpy as np
from ordered_panels import certify,solve,verify_book,issue,candidate


def literal(p,k):
    n,m=p.shape
    for table in product(*[list(permutations(range(m)))for row in p]):
        for col in zip(*table):
            counts=np.bincount(col,minlength=m)
            if np.ptp(counts)>1:break
            s=np.bincount(p[np.arange(n),col],minlength=k)
            d=np.bincount(p.ravel(),minlength=k)
            if np.any(abs(s*m-d)>=m):break
        else:return True
    return False


class FixedOrder(unittest.TestCase):
    def test_small(self):
        try:import ortools
        except ImportError:self.skipTest('generate with ortools==9.14.6206')
        for k,n,m in [(2,2,2),(3,3,2),(3,2,3)]:
            for x in product(permutations(range(k),m),repeat=n):
                p=np.array(x)
                valid=literal(p,k)
                status,t=solve(p,k)
                self.assertEqual(valid,t is not None)
                if valid:certify(p,t,k)
                else:self.assertEqual(status,'INFEASIBLE')

    def test_temporal(self):
        p=[[0,1],[1,0]]
        self.assertRaises(ValueError,certify,p,[[0,1],[1,0]],2)
        self.assertRaises(ValueError,certify,p,[[1,0],[1,0]],2)

    def test_randomized_masks(self):
        p=np.tile([0,1],(4,1))
        a=np.array([[1,1,0,0],[0,0,1,1]],bool)
        b=np.full((2,4,2),-1)
        b[a]=np.tile([[0,1],[1,0]],(2,1))
        self.assertTrue(verify_book(p,a,b,3))
        rng=np.random.default_rng(520)
        for j in range(40):
            y=issue(p,a,b,3,rng)
            self.assertEqual((y==2).sum(),2)
            self.assertEqual(set(y),{0,1,2})
        bad=a.copy();bad[1]=bad[0]
        self.assertRaises(ValueError,verify_book,p,bad,b,3)
        bad=b.copy();bad[1,2]=[1,0]
        self.assertRaises(ValueError,verify_book,p,a,bad,3)
        x,v=candidate(rng)
        self.assertEqual((np.bincount(x.ravel())==28).sum(),14)
        self.assertTrue((v.sum(0)==10).all()and(v.sum(1)==50).all())
