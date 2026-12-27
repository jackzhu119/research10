import unittest
import numpy as np
from ov_reader import vint,elements,ordered,number
from ov_calibration import read_sequence,agreement
from prompt_calibration import calibrate,predict,forecast


class OVCalibration(unittest.TestCase):
    def test_unsigned(self):
        for k in range(1,11):
            v=min(2**(7*k)-1,2**64-1)
            for n in (0,v//2,v):
                b=((1<<(7*k))|n).to_bytes(k,'big')
                self.assertEqual(vint(b),(n,k))
        b=bytes.fromhex('0040f59505ab3684c8d8')
        self.assertEqual(vint(b),(0xf59505ab3684c8d8,10))
        for v in [b'',b'\x00',b'\x00\x00',b'\x01',b'\x20\x40']:
            with self.assertRaises(ValueError):vint(v)
        with self.assertRaises(ValueError):list(elements(bytes.fromhex('818306')))

    def test_precision(self):
        X=np.array([0,1234.5678999876,-.234567891223435,812.23452437689])
        Z=np.array([float(f'{t:.11g}')for t in X])
        self.assertLessEqual(agreement(X,Z),.5001)
        self.assertGreater(agreement(X,Z*1.001),10)

    def test_cue(self):
        v=[32777,33026,33034,32773]
        for i in range(12):
            v.extend([33285 if i in (1,9)else 33286,33025+i,32779,32780,898])
        v.append(32774)
        t=np.column_stack((np.arange(len(v)),v,np.zeros(len(v))))
        keys,ids,y,_=read_sequence(t,1,1)
        self.assertEqual(keys.tolist(),[9])
        np.testing.assert_array_equal(ids,np.arange(12))
        self.assertEqual(y.sum(),2)
        t[4,1]=33285
        with self.assertRaises(AssertionError):read_sequence(t,1,1)

    def test_joint(self):
        rng=np.random.default_rng(0)
        y=np.arange(100)%2==0
        w,err=calibrate(rng.normal(size=(100,8))+y[:,None],y)
        self.assertLess(err,1.e-10)
        A=np.tile(np.arange(12),5)
        Q=rng.normal(size=(60,8))
        u=predict(w,A,Q,1)
        order=np.concatenate([rng.permutation(12)+i*12 for i in range(5)])
        v=predict(w,A[order],Q[order],1)
        np.testing.assert_allclose(u['scores'],v['scores'])
        z=forecast(u['first'],u['scores'],np.array([np.arange(5)]),np.arange(5,10))
        np.testing.assert_array_equal(z['wave_position'].argmax(1),np.arange(5))
        np.testing.assert_array_equal(z['wave_cal_position'].argmax(1),np.arange(5,10))
        np.testing.assert_array_equal(z['wave_set'][:,5:],0)

if __name__=='__main__':unittest.main()
