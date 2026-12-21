import numpy as np
import unittest
from extra_signal import covariances,protocol,epochs
from mi_four import covs
class Test(unittest.TestCase):
    def test_cov(self):
        rng=np.random.default_rng(13)
        x=rng.normal(size=(10,14,100))
        np.testing.assert_allclose(covariances(x),covs(x),atol=1.e-11,rtol=1.e-11)
        with self.assertRaises(ValueError):covariances(np.zeros_like(x))
    def test_groups(self):
        x=np.array([0,2,1,3,3,1,2,0])
        self.assertEqual(protocol(x,4)['invalid'],0)
        self.assertEqual(protocol(x[x!=3],3)['invalid'],0)
        self.assertEqual(protocol(np.array([0,1,0,1,2,2]),3)['invalid'],2)
    def test_independent(self):
        t=np.arange(3)*1400+220
        x=np.random.default_rng(7).normal(size=(8,4200))
        u=epochs(x,200,t,[('pause',5.,6.)])
        x[:,t[0]:t[0]+300]+=1000
        v=epochs(x,200,t,[('pause',5.,6.)])
        for k in ('pre','pause'):np.testing.assert_array_equal(u[k],v[k])
        np.testing.assert_array_equal(u['task'][1:],v['task'][1:])
