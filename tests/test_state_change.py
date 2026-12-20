import unittest
import numpy as np
from state_change import measure,distance,rankcor
class TestChange(unittest.TestCase):
    def test_measure(self):
        rng=np.random.default_rng(4)
        x=rng.normal(size=(20,2));zero=np.array([13.,-25.]);g=np.array([58.,47.])
        vel=(x[:-1]-zero)*g
        path=np.vstack([np.zeros((4,2)),np.cumsum(vel,axis=0)])
        path[8]=np.nan
        n,(gain,z,rms),split=measure(x,path)
        self.assertEqual(n,17)
        np.testing.assert_allclose(gain,g)
        np.testing.assert_allclose(z,zero)
        self.assertLess(np.max(abs(split)),1e-9)
        self.assertLess(np.max(rms),1e-9)
    def test_rank(self):
        self.assertEqual(distance(np.array([1,0,1,5]),np.array([True,False,False,True])),(3.5,4))
        self.assertAlmostEqual(rankcor([0,1,2,3],[4,3,2,1]),-1.)
