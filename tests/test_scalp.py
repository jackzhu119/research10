from unittest import TestCase
import numpy as np
from scalp import LABELS,LAP,BANDS,triad,full_clock,PRE
from rekernel import burg,independent
from forenzo_source import PADS

class ScalpClock(TestCase):
    def test_laplacian(self):
        for label,names in PADS.items():
            a=np.zeros(len(LABELS));a[LABELS.index(label)]=1.
            a[[LABELS.index(t) for t in names.split()]]=-.25
            np.testing.assert_array_equal(a,LAP[LABELS.index(label)])
    def test_bands(self):
        signal=np.random.default_rng(317).normal(size=(7,160)).astype(np.float32)
        y=triad(signal,160*np.arange(7))
        np.testing.assert_array_equal(y[:,1],burg(signal,160*np.arange(7),1))
        for j,x in enumerate(signal):
            np.testing.assert_allclose(y[j],[independent(x,1,b) for b in BANDS],rtol=1e-8)
    def test_window_support(self):
        z=np.random.default_rng(371).normal(size=(62,16000)).astype(np.float32)
        a,b,e=full_clock(z,np.array([4000,11000]),np.array([20,11]),4)
        self.assertEqual(a.shape,(31,62))
        self.assertEqual(b.shape,(2,3,62,3))
        np.testing.assert_allclose(a[20,3]**2,independent(z[3,10880:11040],1),rtol=1e-9)
        x=np.mean([np.sqrt(independent(z[3,4000+40*k-160:4000+40*k],1)) for k in PRE[-1]])
        np.testing.assert_allclose(b[0,-1,3,1],x,rtol=1e-9)
