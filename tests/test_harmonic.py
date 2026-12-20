from unittest import TestCase
import numpy as np
from folded_motion import harmonic,pairings

class Harmonic(TestCase):
    def test_symmetry(self):
        r=np.random.default_rng(60)
        x=r.normal(size=(300,2))
        y=np.sort(abs(x[:,::-1]*r.lognormal(size=(300,1))),axis=1)
        z=y@np.array([[1,1],[1,-1]])
        np.testing.assert_allclose(harmonic(x),harmonic(y),atol=1e-13)
        np.testing.assert_allclose(harmonic(x),-harmonic(z),atol=1e-13)
        self.assertEqual(harmonic(np.zeros((1,2))).item(),0)
        self.assertAlmostEqual(pairings(x,np.sort(abs(z),axis=1)[:,::-1])[0],1.)
        self.assertAlmostEqual(pairings(x,y[:,::-1])[0],-1.)
