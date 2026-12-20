import unittest
import numpy as np
from clock_exit import Epochs,profile
from exit_fast import fast
class TestKernel(unittest.TestCase):
    def test_both_dimensions(self):
        rng=np.random.default_rng(619)
        for d in [1,2]:
            for missed in [0,3]:
                r=np.repeat([1,2,3],26);cap=226 if d==1 else 151
                n=rng.integers(1,cap+1,len(r));n[24:28]=[1,3,5,cap]
                x=[rng.normal(size=(max(0,u-missed),d)) for u in n]
                y=rng.integers(1,d*2+1,len(n))
                a=Epochs(r,y,n,x,missed,d,cap)
                for rev in [True,False]:
                    q=a.prior(rev)
                    np.testing.assert_allclose(fast(q),profile(q),rtol=1e-10,atol=1e-10)
                with self.assertRaises(ValueError):fast(a)
    def test_missing_target_and_singular(self):
        r=np.repeat([1,2],12)
        y=np.tile([1,2,1,3],6);n=np.tile([15,25,19,12],6)
        x=[np.tile([float(u),-u/3],(u-3,1)) for u in n]
        a=Epochs(r,y,n,x)
        np.testing.assert_allclose(fast(a),profile(a),rtol=1e-11,atol=1e-11)
