import unittest
import numpy as np
from exit_balance import contributions,state,moments
class TestBalance(unittest.TestCase):
    def test_state(self):
        rng=np.random.default_rng(101)
        x=rng.normal(size=(15,2))
        vel=(x-np.array([-3,5]))*np.array([12,18])
        p=np.vstack([np.zeros(2),vel.cumsum(0)])[:-1]
        for a,m in [(x,0),(x[3:],3)]:
            g,z,e=state(a,p,m)
            np.testing.assert_allclose(g,[12,18])
            np.testing.assert_allclose(z,[-3,5])
            self.assertLess(max(e),1e-9)
    def test_old_moments(self):
        rng=np.random.default_rng(2223)
        for m in (250,750):
            y=rng.normal(size=m+151)
            for k in [3,60,149,151]:
                x=rng.normal(size=k)
                z=.5*(moments(np.r_[y,x][-m:])-moments(y[-m:]))
                v=contributions(y,x,m)
                np.testing.assert_allclose(z,v[0],atol=1.e-13)
                self.assertGreater(np.linalg.norm(z-v[1]),1e-7)
                self.assertIsNone(contributions(y[-m:],x,m))
