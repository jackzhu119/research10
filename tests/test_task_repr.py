import unittest
import numpy as np
from task_representation import evaluate,basis,projections
class TestRepresentation(unittest.TestCase):
    def test_controls(self):
        g=np.random.default_rng(1002)
        h=45
        w=g.normal(size=(2,40*h))+np.linspace(0,100,40*h)
        v=basis(w,h)
        d=np.stack([projections(v,1)[:,4],projections(v,-1)[:,3]],axis=1)
        path=np.vstack([np.zeros((4,2)),np.cumsum(115*d-150,axis=0)])
        x,y=list(evaluate(w,path,'2D'))
        self.assertEqual(x[2][0].argmin(),4)
        self.assertEqual(y[2][0].argmin(),3)
        self.assertLess(x[2][0,4],1.e-8)
        self.assertLess(y[2][0,3],1.e-8)
