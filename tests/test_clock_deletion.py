import numpy as np,unittest,pandas as pd
from fractions import Fraction as F
from clock_deletion import radius,quantized,profile
from clock_inverse import interval
from cmt_clock import affine
class Deletion(unittest.TestCase):
    def test_slope(self):
        rng=np.random.default_rng(290)
        for j in range(40):
            x=rng.integers(2,50,12).cumsum();y=rng.integers(2,30,12).cumsum()
            _,z=affine(x,y);self.assertAlmostEqual(float(radius(x,y)),z,places=6)
            self.assertEqual(quantized(x,y,0,1),interval(x,y))
            self.assertEqual(radius(x,y)<=F(1,2),interval(x,y)is not None)
    def test_two_sided(self):
        x=[101,110,119,130];y=[0,30,60,90]
        self.assertIsNone(quantized(x,y,0,1))
        self.assertEqual(quantized(x,y,2,0)[1],F(10,3))
        a,b=quantized(x,y,2,1);c,d=quantized(y,x,1,2)
        self.assertEqual(a*d,b*c);self.assertEqual(b*c,1)
        with self.assertRaises(ValueError):quantized(x,y,9,1)

    def test_witness_stride(self):
        x=np.array([[20,120],[580,700],[1100,1290],[2700,2812],[3080,3290]])
        obs=np.c_[x.ravel(),[1,2]*5]
        g=pd.DataFrame(dict(key=np.arange(5),row=2*np.arange(5),cohort='prior'))
        q,a,z=profile(x,obs,[g]);h=a[a.model.eq('original')].iloc[0]
        self.assertEqual(h.accepted,5);self.assertEqual(h.correct,5)
        self.assertEqual(a[a.model.eq('person')].accepted.sum(),0)
