import unittest
import numpy as np
from alias_resolver import matrix,resolve,credits,fingerprints
from spatial_speller import original


class Alias(unittest.TestCase):
    def test_local(self):
        v=original('sides')[:12]
        b=fingerprints(v,np.arange(12)<7)
        np.testing.assert_allclose(b.sum(0),0.,atol=1.e-13)
        self.assertFalse(b[v==1].any())
        self.assertFalse(b[7:].any())
        self.assertEqual(matrix().sum(),120)
        np.testing.assert_array_equal(np.where(matrix()[5])[0],[4,11])
        np.testing.assert_array_equal(fingerprints(v,np.zeros(12)),0.)

    def test_fixed(self):
        v=original('sides')[:12]
        z=np.arange(12.)
        s=v[:,5]
        truth=np.eye(36)[5]
        np.testing.assert_array_equal(resolve(v,s,z),truth)
        np.testing.assert_allclose(resolve(v,s*0,z),np.full(36,1/36))
        np.testing.assert_allclose(resolve(v,s,z[:0]),truth)
        with self.assertRaises(ValueError):resolve(v,s,np.arange(20))
        with self.assertRaises(ValueError):resolve(v[:-1],s[:-1],z[:3])

    def test_equal_mask(self):
        a=np.array([[1,1,0,0],[0,0,1,1]])
        np.testing.assert_allclose(credits([2,2,1,1],[0,1,7,9],a),[0,1,0,0])
        np.testing.assert_allclose(credits([2]*4,[0,1,7,9],a),[0,.5,0,.5])
        np.testing.assert_allclose(credits([2]*4,[0,0,10,9],a),[.25,.25,.5,0])

    def test_only_shared_negatives(self):
        v=original('all')[:12]
        rng=np.random.default_rng(599)
        a=v.copy()
        a[:,5]=a[:,4]
        s=a[:,4];x=rng.standard_normal(12)
        z=x+s*rng.standard_normal(12)*10000
        np.testing.assert_allclose(resolve(a,s,x),resolve(a,s,z+100.))
