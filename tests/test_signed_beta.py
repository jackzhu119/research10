import numpy as np
import unittest
from signed_beta import powers,score,unit
class Invariance(unittest.TestCase):
    def test_scale(self):
        rng=np.random.default_rng(145)
        x=rng.lognormal(size=(61,4,2))
        a=score(powers(x));b=score(powers(x*rng.lognormal(size=(61,1,2))*rng.lognormal(size=(61,4,1))))
        np.testing.assert_allclose(a[:,2],b[:,2],atol=1e-12)
        np.testing.assert_allclose(score(powers(x[:,:,::-1])),-a)
        with self.assertRaises(ValueError):powers(x*0)
    def test_vote(self):
        y=np.array([0,0,1,1])
        r=unit(y,np.array([0,-3,1,2]))
        self.assertEqual(r['BA'],.875)
        self.assertEqual(r['AUC'],1)
