import unittest
from sit_spectrum import NAMES,derive,spectrum
import numpy as np

class SpectralTests(unittest.TestCase):
    def test_common(self):
        rng=np.random.default_rng(202)
        u=rng.normal(size=(6,17,250));z=rng.normal(size=(6,1,250))
        a=spectrum(u)
        np.testing.assert_allclose(a,spectrum(u+z),atol=1.e-11)
        u[:,NAMES.index('Cz')]+=np.cos(2*np.pi*20*np.arange(250)/250)*20
        b=spectrum(u)
        self.assertTrue(((b-a)['beta','local_Cz']>2).all())
        self.assertTrue(((b-a)['alpha','local_Cz'].abs()<1.e-10).all())
