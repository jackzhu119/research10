import unittest
import numpy as np
from iackd_native import normalize,interp,raw_interp,GRIDS,FS,take,powers,fingerprint_stats
class TestNative(unittest.TestCase):
    def test_no_labels_or_common_offset(self):
        t=np.arange(-200,650,10)
        v=interp(np.stack((t,-t),axis=-1),t,GRIDS)
        a=np.arange(2500);x=np.stack((a-1024,1024-a),axis=-1)
        np.testing.assert_allclose(v[0],raw_interp(x,np.array([1024]),GRIDS[0])[0]*1000/FS,atol=1e-10)
        r=np.random.default_rng(8);v=r.normal(size=(6,38,4))
        w=normalize(v);q=normalize(v*9+r.normal(size=(6,1,4))+r.normal(size=(6,38,1)))
        np.testing.assert_allclose(w,q,rtol=1e-10,atol=1e-11)
        z=fingerprint_stats(np.array([w@q.T,w@q[::-1].T]),[0,1,2,3,4,-1])
        self.assertEqual(z.w0_rank.tolist(),[1,1,1,1,1,-1])
        self.assertEqual(z.w1_winner.tolist(),list(reversed(range(6))))
    def test_bounds_and_power(self):
        p=np.sin(2*np.pi*18*np.arange(FS)/FS)
        x=np.stack([p,2*p],axis=1)[:,None,:]
        t=take(x,np.array([-1,0,1]),FS)
        self.assertTrue(np.isnan(t[[0,2]]).all())
        u=powers(t)[1,0,0]
        self.assertAlmostEqual(u[1]-u[0],np.log(4))
