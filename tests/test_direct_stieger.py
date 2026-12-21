import unittest
import numpy as np
from direct_stieger import weights,double_power
from native_signal import spectrum
from rekernel import burg
class Precise(unittest.TestCase):
    def test_burg(self):
        rng=np.random.default_rng(118)
        data=rng.normal(size=(2,1410))+2000
        end=np.arange(160,1400,40)
        for m in [1,2]:
            a=double_power(data,end,m)
            b=spectrum(data[:,end[:,None]+np.arange(-160,0)],'mean' if m==1 else 'linear').T
            np.testing.assert_allclose(a,b,rtol=1e-9,atol=1e-12)
            c=burg(data,end[:,None]-160+np.arange(2)*data.shape[1],m)
            np.testing.assert_array_equal(c,double_power(data.astype('f'),end,m))
    def test_weights(self):
        labels='C3 C1 C5 CP3 FC3 C4 C2 C6 CP4 FC4 F4'.split()
        for choice,r in [('native',0.),('C6->omit',.25),('FC4->F4',0.)]:
            w=weights(labels,choice)
            np.testing.assert_array_equal(w.sum(1),[0.,r])
            self.assertEqual(w[1,-1],-.25 if choice=='FC4->F4' else 0.)
