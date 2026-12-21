import unittest
import numpy as np
from choice_score import eligible,metrics,differences,exhaustive,normalize
class ChoiceTests(unittest.TestCase):
    def test_legal(self):
        for z in [[0],[0,0],[0,-1],[0,2],[0.,1.]]:
            with self.assertRaises(ValueError):eligible(z,2)
        np.testing.assert_array_equal(eligible([1,0,0,1],2),[[1,1],[1,0],[1,1],[0,1]])
        u=eligible([1,2,0],3)
        v=eligible([1,0,2],3)
        np.testing.assert_array_equal(u[:2],v[:2])
    def test_binary(self):
        rng=np.random.default_rng(6)
        z=np.tile([1,0],20)
        a=rng.normal(size=(40,2));b=a.copy();b[1::2]+=rng.normal(size=(20,2))*1000
        d=differences(z,normalize(a),normalize(b))
        np.testing.assert_allclose(d['choice'],0.,atol=1.e-12)
        np.testing.assert_allclose(d['mass'],d['total'],atol=1.e-12)
    def test_kl(self):
        for k in (2,3,4):
            true,wrong=exhaustive(k)
            self.assertGreater(true['total'],0)
            if k>2:
                self.assertLess(true['choice'],0)
                self.assertGreater(wrong['choice'],0)
            else:
                self.assertAlmostEqual(true['choice'],0.)
                self.assertAlmostEqual(wrong['choice'],0.)
