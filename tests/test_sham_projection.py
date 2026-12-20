from unittest import TestCase
import numpy as np
from itertools import permutations,product
from sham_projection import evaluate

class ShuffledProjection(TestCase):
    def test_exact(self):
        r=np.random.default_rng(100)
        g=np.repeat([1,2,3],[3,4,1]);w=np.repeat([2.,.7,4.],[3,4,1])
        x=r.normal(size=(8,5));z=r.normal(size=(8,3));y=r.integers(-1,2,8)
        res,check=evaluate(x,y,z,g,w)
        self.assertEqual(check['dof'],2)
        aligned=[]
        for a,b in product(permutations(range(3)),permutations(range(3,7))):
            ix=np.array([*a,*b,7])
            alt,_=evaluate(x,y,z[ix],g,w)
            aligned.append(alt['residual'])
        np.testing.assert_allclose(np.mean(aligned,axis=0),res['sham'],atol=1e-11)
        col=np.column_stack((z*11,z[:,1],np.ones(len(x))))
        other,stat=evaluate(x,y,col,g,w)
        self.assertEqual(check['rank'],stat['rank'])
        for k in res:np.testing.assert_allclose(other[k],res[k],atol=1e-11)
