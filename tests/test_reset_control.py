import unittest
import numpy as np
from reset_control import forecast,path,reference,assess

class CausalControl(unittest.TestCase):
    def test_blind_all_future(self):
        x=np.arange(40)-19.5
        for length,offset in [(10,0),(40,0),(10,5)]:
            v=forecast(x,length,offset)
            for i in range(len(x)):
                z=x.copy();z[i:]=-830
                np.testing.assert_array_equal(v[:i+1],forecast(z,length,offset)[:i+1])
            if length==10 and offset==0:np.testing.assert_array_equal(v[::10],0)
    def test_exhaustion_and_oracle(self):
        v=reference()
        np.testing.assert_allclose(v.oracle.iloc[[0,-1]],[.5,1])
        np.testing.assert_allclose(v.deterministic.iloc[:5],0)
        a=np.r_[np.ones(5),-np.ones(5)]
        j,p=path(a)
        np.testing.assert_array_equal(p[5:],-1)
        np.testing.assert_array_equal(assess(p,a)[5:],1)
        with self.assertRaises(ValueError):path(np.r_[a[:-1],1])
