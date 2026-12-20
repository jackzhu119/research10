import unittest
import numpy as np
from clock_code import infer
class Decoding(unittest.TestCase):
    def test_one_error(self):
        a=np.tile([12,34,56,78],(5,1))
        for i in range(4):
            for j in range(5):
                for label in [12,34,56,78,99]:
                    q=a[:,i].copy();q[j]=label
                    path,ties,d,e,ok=infer(a,q,np.ones(5,bool))
                    self.assertEqual(path[-1],i)
                    self.assertEqual(e[-1],int(q[j]!=a[j,i]))
                    self.assertTrue(ok[-1])
                    self.assertEqual(d[-1],5)
    def test_equal(self):
        a=np.tile([22,22,44,44],(4,1))
        choice,ties,d,e,ok=infer(a,a[:,0],np.ones(4,bool))
        self.assertFalse(ok.any())
        self.assertEqual(ties[-1].sum(),2)
    def test_prefix(self):
        rng=np.random.default_rng(81)
        a=rng.integers(1,6,(30,4));y=rng.integers(1,6,30);use=rng.random(30)>.25
        allrows=infer(a,y,use)
        for n in range(31):
            for full,part in zip(allrows,infer(a[:n],y[:n],use[:n])):
                np.testing.assert_array_equal(full[:n+1],part)
        y[~use]=300
        for full,part in zip(allrows,infer(a,y,use)):
            np.testing.assert_array_equal(full,part)
