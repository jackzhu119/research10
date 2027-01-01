import unittest
import numpy as np
from context_centroid import fit,predict


class PastOnly(unittest.TestCase):
    def setUp(self):
        self.x=np.eye(5)[[[0,1,2],[1,2,3],[2,3,4],[3,4,0],[4,0,1]]]
        self.y=np.array([3,4,0,1,2])
        self.m=fit(self.x,self.y)

    def test_three(self):
        r=predict(self.m,self.x)
        np.testing.assert_array_equal(r['centroid'],np.eye(5)[self.y])
        np.testing.assert_allclose(r['mode'],.2)
        np.testing.assert_allclose(predict(self.m,self.x[:,::-1])['permuted'],r['permuted'])
        for k,a in r.items():
            np.testing.assert_allclose(predict(self.m,4*self.x+np.arange(3)[None,:,None])[k],a)
            np.testing.assert_allclose(predict(self.m,self.x[[2]])[k][0],a[2])

    def test_missing(self):
        m=fit(self.x[:-1],self.y[:-1])
        r=predict(m,np.zeros_like(self.x[:1]))
        for a in r.values():
            np.testing.assert_allclose(a,[[.25,.25,0,.25,.25]])
        r=predict(m,self.x)
        for a in r.values():np.testing.assert_array_equal(a[:,2],0.)

    def test_bad(self):
        for y in ([0]*4,[1,2,3,4,5],[-1]*5,np.ones(5)):
            with self.assertRaises(ValueError):fit(self.x,y)
        for x in [self.x[:,:2],self.x[:,:,:4],self.x[0],self.x*np.nan]:
            with self.assertRaises(ValueError):predict(self.m,x)
