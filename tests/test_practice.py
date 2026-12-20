import unittest
import numpy as np
from practice_clock import alignment,exposure
class Tests(unittest.TestCase):
    def test_identifiability(self):
        z=np.tile([1,2],13)
        self.assertEqual(alignment(z),'both')
        z[0]=2
        self.assertEqual(alignment(z),'second')
        z[1]=1
        self.assertEqual(alignment(z),'first')
        z[2]=2;z[4]=2
        self.assertEqual(alignment(z),'neither')
    def test_only_prior(self):
        np.testing.assert_array_equal(exposure([1,2,1,2],[9,6,8,75],7),[[0,0],[7,0],[7,6],[7,6]])
        a=exposure([2,1,2],[750,750,1])
        np.testing.assert_array_equal(a[2],[750,750])

class MetadataTests(unittest.TestCase):
    def test_overlap(self):
        from kim_intervals import overlap
        x=np.random.default_rng(7).normal(size=(62,6500))
        for k in (0,920,960,1000,1040):
            self.assertEqual(overlap(x[:,:3500],x[:,3500-k:]),k)
    def test_opaque(self):
        from kim_intervals import decode_group
        ref=np.zeros(1,dtype=[(k,object) for k in ('s0','s1','s2','arr')])
        ref[0]=(b'',b'MCOS',b'string',np.array([3707764736,2,1,1,1,1],dtype='u4'))
        prefix=b'\0\1IM\0\0\0\0'
        sub=np.array([14,96,6,8,15,0,5,8,1,6,1,0,13,48],dtype='<u4').tobytes()
        for g in ('MM','MC','CM'):
            payload=sub+np.array([1,2,1,1,2],dtype='<u8').tobytes()+g.encode('utf-16-le')+bytes(4)
            self.assertEqual(decode_group(ref,np.frombuffer(prefix+payload,'u1')),g)
            with self.assertRaises(AssertionError):decode_group(ref,np.frombuffer(prefix+payload*2,'u1'))
