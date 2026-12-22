import unittest,numpy as np
from cmt_timing import GRID,weights,shift,crossed,predict,analyze,at,GG
class Timing(unittest.TestCase):
    def test_shift(self):
        t=np.array([650.,705.,451.,553.]);b=np.arange(4);z=np.array([0,0,2,2])
        p=3+(GRID[None,None]-t[:,None,None])*.0002
        h,g,c=shift(p,t)
        np.testing.assert_allclose(h[:,0],np.tile(3+.0002*(400-t),(4,1)))
        np.testing.assert_allclose(c[:,0],3.04,atol=1.e-10)
        a=crossed(h,g,b,z)
        self.assertAlmostEqual(a['observed'][0],a['timing'][0])
        self.assertAlmostEqual(a['shape'][0],0)
        self.assertAlmostEqual(a['covariance'][0],0)
    def test_amplitude(self):
        t=np.array([650.,705.,451.,553.]);b=np.arange(4);z=np.array([0,0,2,2])
        x=np.broadcast_to((z+1)[:,None,None],(4,2,len(GRID)))
        h,g,c=shift(x,t);a=crossed(h,g,b,z)
        np.testing.assert_allclose(a['shape'],2.)
        np.testing.assert_allclose(a['timing'],0.)
    def test_joint(self):
        b=np.repeat(np.arange(1,9),6);s=np.tile(np.repeat([0,1,2],2),8)
        t=np.tile([440.,620.,500.,510.,600.,640.],8)
        x=10+np.abs(GRID[None,None]-t[:,None,None])*.001+np.abs(GRID[None,None]-400.)*.003
        m=predict(x,t,b)
        self.assertLess(m['joint_mse'][0],1.e-12)
        self.assertGreater(m['go_mse'][0],1.e-5)
        v,k=analyze(x,b,s,t)
        self.assertAlmostEqual(v[1]['go'][0]-v[1]['predicted'][0],v[1]['residual'][0])
        self.assertLess(k['error'][0],1.e-12)
    def test_support(self):
        np.testing.assert_allclose(weights(np.array([1,1,1,2])),[1/6,1/6,1/6,1/2])
        with self.assertRaises(ValueError):at(np.ones((1,1,len(GRID))),np.array([[-2700.]]))
