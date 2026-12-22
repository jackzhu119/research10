import unittest,numpy as np
from recovery_external import evaluate,nonoverlap
class External(unittest.TestCase):
    def test_sampling(self):
        for fs in (128,160,1000):
            x=np.random.default_rng(262).normal(size=(3,8*fs))
            a=nonoverlap(x,5*fs//2)
            self.assertEqual(a.shape,(3,3,5*fs//2))
            z=evaluate(a,fs)
            self.assertEqual(len(z),27)
            self.assertTrue((z['n']==3).all())
            self.assertTrue((z.band_certificate.dropna()<=z.band_win.dropna()).all())
            self.assertTrue((z.crop_certificate<=z.crop_win).all())
    def test_signal(self):
        a=np.cos(2*np.pi*20*np.arange(400)/160.)
        t=evaluate(np.tile(a,(4,3,1)),160)
        self.assertLess(t[t.method=='raw'].risk.max(),1.e-24)
        self.assertGreater(t[t.method=='difference'].risk.min(),0)
