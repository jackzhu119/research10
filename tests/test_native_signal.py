import unittest
import numpy as np
from native_signal import spectrum,amplitudes,Axes,simulate,project,laplacians
from rekernel import independent
from contact_fast import batch
class NativeTests(unittest.TestCase):
    def test_spectrum(self):
        rng=np.random.default_rng(664)
        signals=rng.normal(size=(3,160))
        for k,method in enumerate(['none','mean','linear']):
            expected=[independent(v,k) for v in signals]
            np.testing.assert_allclose(spectrum(signals,method),expected,rtol=1e-10)
        np.testing.assert_allclose(amplitudes(signals.T,[160])[0]**2,spectrum(signals))
    def test_montage(self):
        x=np.array([[1,3,5],[4,7,9]])
        np.testing.assert_array_equal(laplacians(x,['p3','p2','p4'],dict(P3=['P2','P4'])),[[-3],[-4]])
        with self.assertRaises(ValueError):laplacians(x,['P1','P1','P3'])
    def test_independent_clock(self):
        rng=np.random.default_rng(817)
        for d in [1,2]:
            a=rng.normal(size=(250,151,d))*7
            p=np.stack([np.zeros(d),np.ones(d)],axis=1)
            expected=batch(a.reshape(-1,d),np.full(250,151),feedback=1.5)
            np.testing.assert_array_equal(expected,[simulate(x,p) for x in a])
    def test_queues(self):
        z=Axes(length=3)
        z.consume(1,np.array([[1,2],[2,3]]))
        np.testing.assert_allclose(z.affine()[0],[.5,.5])
        self.assertEqual(z.empty(),(False,True))
        z.consume(1,np.array([[3,4]]))
        np.testing.assert_allclose(z.affine()[0],[2,np.sqrt(2/3)])
        b=Axes(length=3);b.seed(z)
        np.testing.assert_array_equal(b.affine(),z.affine())
        np.testing.assert_array_equal(project(np.array([[1,2,3,4,5,6]]),'MIOSA2'),[[-1,-3]])
