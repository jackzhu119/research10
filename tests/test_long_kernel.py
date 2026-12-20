import unittest
import numpy as np
from rekernel import independent,burg
from long_kernel import active,power
class Tests(unittest.TestCase):
    def test_witness(self):
        g=np.random.default_rng(267)
        wave=(g.normal(size=(3,2000))+.1*np.arange(2000)).astype('f')
        e=np.array([900,1100,1383,1999])
        for width in (160,480,500,520):
            for trend in (1,2):
                z=power(wave,e,width,trend)
                f=np.array([[independent(x[h-width:h],trend) for x in wave] for h in e])
                np.testing.assert_allclose(z,f,rtol=1.e-8)
                if width==160:
                    loc=e[:,None]-160+np.arange(3)*2000
                    np.testing.assert_array_equal(z,burg(wave,loc,trend))
        with self.assertRaises(ValueError):power(wave,np.array([400]),500,1)
    def test_boundaries(self):
        np.testing.assert_array_equal(active(np.array([400,1000]),np.array([2,1])),[440,480,1040])
