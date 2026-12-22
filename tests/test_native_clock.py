import unittest
import numpy as np
from native_clock import crop,fixed,native
class TestFixedClocks(unittest.TestCase):
    def test_endpoint(self):
        for fs in (250,1000):
            x=np.random.default_rng(127).normal(size=(3,16*fs));cue=fs+1
            got,p=fixed(x,cue,fs)
            np.testing.assert_allclose(got[0].mean(1),x[:,fs//2:fs].mean(1))
            np.testing.assert_array_equal(crop(x,fs+.25,fs),x[:,fs//2+1:fs+1])
            x[:,fs*2:]+=100
            b,e=fixed(x,cue,fs)
            np.testing.assert_array_equal(got[:3],b[:3]);np.testing.assert_array_equal(p[:3],e[:3])
            self.assertFalse(np.array_equal(got[3],b[3]))
    def test_native(self):
        fs=250;x=np.arange(4500)[None,:]
        m,a,eps=native(x,fs+1,4*fs+1.3,fs)
        np.testing.assert_allclose(a[3]+m[3,:,None],x[:,876:1001])
        self.assertIsNone(crop(x,fs//2-1,fs))
        self.assertTrue(np.isnan(fixed(x,np.nan,fs)[0]).all())
if __name__=='__main__':unittest.main()
