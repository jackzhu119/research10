import unittest
import numpy as np
from scipy.special import ndtr
from layout_expectation import expected,numerical,_law


class Theory(unittest.TestCase):
    def test_axes(self):
        for h in [2,3,6]:
            x=np.eye(h,dtype=int)[np.stack(np.divmod(np.arange(h*h),h))].transpose(0,2,1).reshape(2*h,h*h)
            a=np.tile(x,(4,1))
            w,g,z=_law(*a.shape,a.astype(np.uint8).tobytes())
            for d in [0.,1.,-1.,2.]:
                f=expected(a,d)
                np.testing.assert_allclose(f,[ndtr(d/np.sqrt(2)),ndtr(d*z)@w,ndtr(d*g)@w],atol=1.e-12)

    def test_nonuniform(self):
        a=np.array([[0,1,1],[1,1,1],[1,0,0],[1,0,1],[0,1,0]])
        v=expected(a,np.array([0.,1.]))
        np.testing.assert_allclose(v[0],.5)
        m,se=numerical(a,1.,16384,622)
        self.assertTrue((abs(m-v[1])<6*se).all())

    def test_homogeneous(self):
        rng=np.random.default_rng(0)
        a=np.stack([rng.permutation([0,0,0,1,1])for _ in range(40)]).T
        v=expected(a,1.)
        self.assertAlmostEqual(v[0],v[2],places=12)
        with self.assertRaises(ValueError):expected(a,float('nan'))
