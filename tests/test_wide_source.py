import unittest
import numpy as np
from wide_source import covariance

class Covariance(unittest.TestCase):
    def test_respects_cut_and_projection(self):
        rng=np.random.default_rng(81);x=rng.normal(size=(14,900));fs=250
        z=covariance(x,fs,[250]);a=covariance(x[None,...],fs,[250])
        np.testing.assert_array_equal(z,a)
        x[:,875:]=1000.
        np.testing.assert_array_equal(z,covariance(x,fs,[250]))
        np.testing.assert_allclose(np.trace(z,axis1=-2,axis2=-1),1.,rtol=2.e-7)
        np.testing.assert_allclose(z.sum(-1),0.,atol=1.e-7)
        with self.assertRaises(ValueError):covariance(x,fs,[300])
