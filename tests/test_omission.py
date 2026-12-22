import unittest
import numpy as np
from omission import intervention,candidate

class OmitTest(unittest.TestCase):
    def test_algebra(self):
        rng=np.random.default_rng(175)
        for L in range(3,16):
            for h in [0,2,L]:
                b=[rng.normal(size=h),rng.normal(size=L)]
                for n in [2,L,2*L]:
                    x=rng.normal(size=n)
                    for sign in (0,1):
                        z=intervention(b,x,sign,L)
                        for j,k in enumerate([sign,1-sign],1):
                            np.testing.assert_allclose(z[:2,j],candidate(b,x,k,L),rtol=1.e-10)
    def test_no_bias(self):
        q=[np.ones(12)+3,np.ones(12)-3]
        m,sd,w=intervention(q,np.full(4,4.),0,12)
        np.testing.assert_array_equal(m,[1,1,2])
        self.assertTrue((sd>0).all())
