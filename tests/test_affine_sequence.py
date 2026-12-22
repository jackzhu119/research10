import unittest
import numpy as np
from scipy.optimize import linprog
from affine_sequence import fit,register,omit,alternatives,bound

def oracle(x,y):
    a=np.column_stack([np.ones_like(x),x])
    v=linprog([0,0,1],np.column_stack([np.vstack([a,-a]),-np.ones(2*len(x))]),
               np.r_[y,-y],bounds=[(None,None),(None,None),(0,None)],method='highs')
    if not v.success:raise ArithmeticError
    return v.fun
class FitTest(unittest.TestCase):
    def test_chebyshev(self):
        rng=np.random.default_rng(129)
        for n in (3,7,12,40,60):
            for _ in range(12):
                x=rng.uniform(.1,5,n).cumsum();y=rng.uniform(.1,9,n).cumsum()-5
                f=fit(x,y)
                self.assertAlmostEqual(f.error,oracle(x,y),places=8)
                self.assertAlmostEqual(max(abs(y-f.intercept-x*f.slope)),f.error,places=8)
                self.assertGreater(f.slope,0)
    def test_challenger(self):
        rng=np.random.default_rng(12)
        for n,m in [(4,4),(4,5),(8,8),(9,10)]:
            for _ in range(8):
                x=rng.uniform(1,10,n).cumsum();y=rng.uniform(1,10,m).cumsum()
                v,w,_,used,total=register(x,y)
                ab=alternatives(n,m);lower=bound(x,y,ab)
                result=[fit(x[omit(n,i)],y[omit(m,j)]).error for i,j in ab]
                self.assertTrue(np.all(lower<=np.array(result)+1.e-10))
                self.assertEqual(len(result),total)
                self.assertLessEqual(used,total)
                self.assertAlmostEqual(w[0].error,sorted(result)[m-n])
    def test_exact_and_ambiguous(self):
        y=np.array([1.,4.,7.,13.,21.,22.])
        for k in range(len(y)):
            x=(np.delete(y,k)+10)/1.12
            best,_,decisive,_,_=register(x,y)
            self.assertEqual(best[1],(-1,k));self.assertTrue(decisive)
            self.assertAlmostEqual(best[0].error,0)
        self.assertFalse(register(np.arange(7),np.arange(8))[2])
        self.assertFalse(register(np.arange(7),np.arange(7))[2])
        with self.assertRaises(ValueError):register(np.arange(4),np.arange(6))
        with self.assertRaises(ValueError):fit([0,0,1],[1,2,3])
