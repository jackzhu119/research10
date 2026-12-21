import unittest
import numpy as np
from native_signal import amplitudes
from precision_source import offset_power
from rekernel import burg
class PrecisionTests(unittest.TestCase):
    def test_float_offset(self):
        rng=np.random.default_rng(894)
        a=rng.normal(size=(1000,6))
        t=np.arange(160,1000,40)
        for j,k in enumerate(('mean','linear'),1):
            exact=amplitudes(a,t,k)
            x=128000.+a
            np.testing.assert_allclose(amplitudes(x,t,k),exact,rtol=1e-8)
            z=offset_power(x,t,j)
            b=np.sqrt(z.astype(float))
            e=np.sqrt(burg(x.T,t[:,None]-160+np.arange(6)*len(x),j))
            self.assertLess(abs(b-exact).sum(),.001*abs(e-exact).sum())
            np.testing.assert_allclose(b,exact,rtol=1e-5)
