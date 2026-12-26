import unittest,sys
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/x)for x in ['src','audit']]
import numpy as np
from multiview import *
class ProductTests(unittest.TestCase):
    def test_transfer(self):
        rng=np.random.default_rng(555)
        V=[];F=[];h=rng.normal(size=9)
        for n in (18,20,17):
            g=np.arange(n)%3
            V.append(group_residual(rng.normal(size=(n,11)),g))
            F.append(rng.normal(size=(3,9))[g])
        a=rng.uniform(.2,1.2,size=3)
        for s in (2,3):
            w=product(V[:s]);self.assertGreater(w.lo,0.)
            for j in range(11):
                X=[q[:,j,None]*c*h+f for q,c,f in zip(V,a,F)][:s]
                v=w.responses[j]*np.prod([np.linalg.norm(q[:,j])*c for q,c in zip(V,a)][:s])
                self.assertAlmostEqual(w.scalar([z@h for z in X]),v*(h@h)**s,places=7)
                if s==2:np.testing.assert_allclose(w.cross(X),v*np.outer(h,h),atol=1.e-10)
                else:np.testing.assert_allclose(w.trace(X),v*h*(h@h),atol=1.e-10)
    def test_obstruction(self):
        u=np.array([[1.,-1.,2.],[1.,-1.,3.]])
        for d in (1,3,5):self.assertLess(product([u]*d).hi,1.e-6)
        self.assertGreater(product([u,u]).lo,0.)
        u[:,1]=0
        self.assertEqual(product([u,u]).hi,0.)
if __name__=='__main__':unittest.main()
