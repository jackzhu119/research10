import unittest
import numpy as np
from physio_clock import wfdb,Cues,compare
from fixed_drive import spatial,alpha,rightward,features

class TestPhysio(unittest.TestCase):
    def test_wfdb(self):
        header=b'\x00X\x17\xfc## time resolution: 160\x00\x00\xec\xff\xff\xff\xff\x01\x00'
        a=b'\x00X\x10\xfcT0 duration: 4.1'
        b=b'\x00\xec\x00\x00(\x05\x00X\x11\xfcT2 duration: 4.05\x00'
        c=wfdb(header+a+b+b'\x00\x00')
        np.testing.assert_equal(c.start,[0,1320])
        np.testing.assert_equal(c.n,[656,648])
        self.assertEqual(compare(c,c)['matched_printed'],2)
        with self.assertRaises(ValueError):wfdb(header+a+b'\x01\x00')
    def test_clock(self):
        for fs in (128,160,200,250,512):
            t=np.arange(fs*5)/fs
            s=np.sin(2*np.pi*10*t);ends=np.arange(1,101)*fs//25+fs
            z=np.array([s,3*s])
            a=alpha(z,ends,fs)
            np.testing.assert_allclose(rightward(a),np.sqrt(2),rtol=1.e-10)
            z[:,ends[0]:]*=10000.
            np.testing.assert_array_equal(alpha(z,ends[:1],fs),a[:1])
            with self.assertRaises(ValueError):alpha(z,np.array([0]),fs)
    def test_censor(self):
        fs=160;c=Cues(fs,np.array([0.,1.,5.1,9.1]),np.array([1,4.1,4.1,3.99]),np.array([0,1,2,1]),np.arange(4))
        t=np.arange(14*fs)
        names=['C1','C2','C3','C4','C5','C6','CP3','CP4','FC3','FC4']
        x=np.stack([t]*len(names))
        np.testing.assert_array_equal(spatial(x,names),np.zeros((2,len(t))))
        keep,p,p0,counts=features(x,names,c)
        np.testing.assert_array_equal(keep,[1,2])
        self.assertEqual(p.shape,(2,100,2));self.assertEqual(counts['short'],1)
        self.assertFalse(np.isfinite(p0[0]).any())
