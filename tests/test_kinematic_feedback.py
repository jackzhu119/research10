from kinematic_feedback import *
import unittest
class Knots(unittest.TestCase):
    def test_linear(self):
        # Exact affine with a power-of-two denominator spanning signs, then rounded.
        x=np.arange(-1000,1000,dtype=float)[:,None]*np.array([1.,-33.06372,15777879.,0.])
        x[:,1]=np.arange(-1000,1000)*(-132253/4096.)
        self.assertFalse(forced(x.astype('f')).any())
        with self.assertRaises(ValueError):forced(x)
    def test_crease(self):
        x=np.zeros((360,7),'f')
        x[90:200,0]=x[90:200,5]=np.arange(110)
        x[200:,0]=x[200:,5]=110
        x[1:,3]=x[:-1,5]
        m=coincidence(x)
        self.assertEqual(m['target'],2)
        self.assertEqual(m['position_0'],2)
        self.assertEqual(m['velocity_0'],0)
        self.assertEqual(m['velocity_1'],1)
        self.assertEqual(m['position_4'],0)
    def test_rounding_gap(self):
        x=np.ones((3,1),'f')
        x[1]=np.nextafter(x[0],np.float32(2))
        self.assertFalse(forced(x).any())
        x[1]=np.nextafter(x[1],np.float32(2))
        self.assertTrue(forced(x)[1,0])
    def test_step(self):
        x=np.zeros((2100,7),'f')
        x[:700,2]=3;x[:700,3]=4;x[700:,0]=2
        b=event_curves(x,np.array([700,750]))
        self.assertEqual(b['speed'][0,19],5)
        self.assertEqual(b['zero'][0,20],1)
        self.assertEqual(b['zero'][1,18],1)
        self.assertEqual(b['path_per_s'][0,20],40)
        with self.assertRaises(ValueError):event_curves(x,np.array([500]))
