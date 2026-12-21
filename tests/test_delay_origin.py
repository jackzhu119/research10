import unittest
import numpy as np
from delay_origin import features,localize
class Delay(unittest.TestCase):
    def test_support(self):
        rng=np.random.default_rng(10)
        t=np.arange(8)*1344+400
        a=rng.normal(size=(17,t[-1]+500))
        u=features(a,160,t)
        a[:,t[1]:t[1]+200]+=rng.normal(size=(17,200))
        w=features(a,160,t)
        for k in u:
            if k.startswith('active'):self.assertFalse(np.array_equal(u[k],w[k]))
            else:np.testing.assert_array_equal(u[k],w[k])
    def test_alignment(self):
        # Cue 1 (zero-based) begins with the second member.
        x=np.array([1.,1.,0.,0.,1.,1.,0.,0.,1.,1.])[:,None]
        self.assertEqual(localize(x,0)['accuracy'],100)
        self.assertEqual(localize(x,1)['accuracy'],0)
        self.assertEqual(localize(x[:3],0)['accuracy'],50)
        self.assertEqual(localize(x*0,1)['accuracy'],50)
