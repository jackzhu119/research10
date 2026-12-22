import numpy as np,unittest
from cmt_context import project,transform
class Context(unittest.TestCase):
    def test_components(self):
        t=np.arange(2500)*.001
        a=np.array([np.sin(2*np.pi*f*t)for f in [3.6,22.,88.,110.4]])
        b,c,d,e=project(a)
        self.assertLess(e,1e-12)
        np.testing.assert_allclose(b.sum(axis=-2),transform(a[:,1000:1500]),atol=2.e-7)
        for k,x in enumerate(b):
            self.assertLess(np.abs(np.delete(x,k,axis=0)).max(),1e-12)
        self.assertAlmostEqual(np.linalg.norm(b[1])**2,.5,6)
    def test_ramp(self):
        a=np.array([np.arange(2500.)*3+8])
        b,c,d,e=project(a)
        np.testing.assert_allclose(d,[[3.,3.,0.]])
