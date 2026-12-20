import unittest
import numpy as np
from clock_exit import Epochs
from reset_path import select,infer,history
class ResetTests(unittest.TestCase):
    def test_choice(self):
        opts=dict(C=[151,7],P=[9,8],Z=[9,8])
        self.assertEqual(select([151,7],opts),('C','C'))
        self.assertEqual(select([9,8],opts),('PZ','P'))
        self.assertEqual(select([9,7],opts),('none','C'))
        with self.assertRaises(ValueError):select([9],opts)
    def test_horizon(self):
        run=np.repeat([1,2,3],4);y=np.tile([1,2,3,4],3)
        n=np.full(12,10);x=[np.arange(20).reshape(10,2)+i for i in range(12)]
        a=Epochs(run,y,n,x,0,2,151)
        rule=('carry','HV',750)
        c=history(a,rule,1);z=history(a,rule,2);p=z.parameter(c)
        np.testing.assert_array_equal(p.mu[4],c.mu[4])
        self.assertEqual(p.mu[5,0],z.mu[5,0])
        self.assertEqual(p.mu[5,1],c.mu[5,1])
        np.testing.assert_array_equal(p.mu[7],z.mu[7])
        answer=next(infer(a,rule))[0]
        for j in range(6,12):a.x[j]*=100
        self.assertEqual(next(infer(a,rule))[0],answer)
