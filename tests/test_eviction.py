import unittest
import numpy as np
from eviction import enclose,compatible,shifts,correct,relations
from fixed_observation import direct,tracks

class TestEviction(unittest.TestCase):
    def test_exact(self):
        rng=np.random.default_rng(131)
        for n,L in ((40,125),(14,31),(10,20),(47,48),(60,66)):
            y=np.r_[np.tile([0,1],7),rng.integers(2,size=26)]
            x=rng.normal(size=(len(y),n))
            u=direct(x,y,L);m=u[:,0];v=u[:,1]**2+m**2
            d,e,t=tracks(x,u)
            boxes=[enclose(a,b) for a,b in zip(x,d,strict=True)]
            for j in range(14,len(y)-1):
                rows,z=shifts(x,j,L);truth=correct(y,j,n,L)
                q=(rows==truth).all(1)
                np.testing.assert_allclose(z[q][0],[m[j+1]-m[j],v[j+1]-v[j]],atol=1e-12)
                a,b=compatible(boxes[j],boxes[j+1],z)
                self.assertTrue(a[q].item() and b[q].item())
                self.assertTrue(boxes[j].contains(*u[j]))
                if L%n==0:self.assertEqual(truth[1],-1)
    def test_ambiguous(self):
        v=enclose(np.zeros(4),np.full(4,2047,int))
        self.assertTrue(v.contains(0.,1.))
        self.assertTrue(np.isinf(v.high_sd))
        rng=np.random.default_rng(141)
        x=rng.normal(size=(100,90));par=rng.normal(size=(100,2));par[:,1]=np.exp(par[:,1]-3)
        d,_,_=tracks(x,par)
        for a,b,p in zip(x,d,par,strict=True):
            self.assertTrue(enclose(a,b).contains(*p))
    def test_links(self):
        p,v=relations(6,[(5,3,0)])
        np.testing.assert_array_equal(p,[0,0,0,0,4,0])
        np.testing.assert_array_equal(v,[0,1,1,0,0,0])
        with self.assertRaises(ValueError):relations(6,[(5,3,0),(5,3,1)])
