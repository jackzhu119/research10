import unittest
import numpy as np
from schedule_audit import votes,evaluate

class Schedule(unittest.TestCase):
    def test_holdout(self):
        y=np.array([[1,-1,-1,1,-1],[1,-1,1,-1,1],[-1,1,-1,1,np.nan]])
        z=votes(y,y,2)
        self.assertEqual(z['nearest'][0].tolist(),[1.,-1.,1.,-1.,1.])
        self.assertEqual(z['majority'][0].tolist(),[0.,0.,0.,0.,1.])
        w=y.copy();w[0,2:]*=-1
        for k,v in votes(w,w,2).items():np.testing.assert_array_equal(v[0],z[k][0])
        self.assertTrue(np.all(evaluate(np.zeros_like(y),y)[:,:2]==50))
