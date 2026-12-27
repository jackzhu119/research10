import unittest
import numpy as np
from p3_exposure import means,waveform,allowed_and_scores


class TestP3Exposure(unittest.TestCase):
    def test_repeat_boundary(self):
        c=np.tile(np.arange(5),(5,8))
        u=np.arange(200).reshape(c.shape)
        v=u.copy()
        v[:,10:]=0
        np.testing.assert_equal(means(u,c,2),means(v,c,2))
        self.assertFalse(np.array_equal(means(u,c,None),means(v,c,None)))
        with self.assertRaises(ValueError):means(u,c*0,2)

    def test_car_scaling(self):
        rng=np.random.default_rng(279)
        u=rng.normal(size=(200,7,19))
        r=waveform(u)
        np.testing.assert_allclose(waveform(u*3),r,atol=1.e-11)
        np.testing.assert_allclose(waveform(u+1.),r,atol=1.e-11)
        with self.assertRaises(ValueError):waveform(np.zeros_like(u))

    def test_balanced_visits(self):
        c=np.tile(np.arange(5),(4,8))
        d,cert,x=allowed_and_scores(c,np.arange(c.size),-np.arange(c.size))
        np.testing.assert_equal(d,np.full((4,5),8))
        self.assertEqual(cert['forced'],0)
        self.assertEqual(cert['paths'],120)
        np.testing.assert_equal(x['all_neural'],x['all_joint'])
        np.testing.assert_equal(x['two_pre'],x['two_joint_pre'])
