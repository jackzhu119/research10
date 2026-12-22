import unittest
import numpy as np
from eye_physiology import CH,LEVELS,bipolar,take,times
from pause_transfer import anatomical,LEADS

class RawTest(unittest.TestCase):
    def test_common_and_bridge(self):
        x=np.random.default_rng(148).normal(size=(4,len(CH),1000))
        a=bipolar(x)
        b=bipolar(x+np.arange(1000)[None,None,:])
        np.testing.assert_allclose(a[:,:6],b[:,:6],atol=1e-11)
        x[:,CH.index('FC3')]+=np.sin(np.arange(1000))
        c=bipolar(x)
        np.testing.assert_array_equal(c[:,1:],a[:,1:])
        self.assertTrue(np.any(abs(c[:,0]-a[:,0])>0))
        w=c[:,0]-c[:,0].mean(-1,keepdims=True)
        p=np.abs(np.fft.rfft(w*np.hanning(1001)[:-1],axis=2)[...,13:31])**2
        np.testing.assert_allclose(np.diff(np.log(p.sum(-1)),axis=1)[:,0],anatomical(x[:,:len(LEADS)],1000)[:,0])
    def test_clock_and_support(self):
        z=dict(cue=np.array([2180,10000]),off=np.array([6500,14400]),legacy=np.array([0,7850]))
        v=times(z);self.assertEqual(len(v),len(LEVELS))
        np.testing.assert_array_equal(v[4],[5000,12850])
        np.testing.assert_array_equal(v[6],z['off'])
        a=take(np.arange(16400)[None,:],v[-1])
        self.assertEqual(a[-1,-1,-1],16399)
        with self.assertRaises(ValueError):take(np.arange(16399)[None,:],v[-1])
        z['legacy'][1]=7400
        with self.assertRaises(ValueError):times(z)
