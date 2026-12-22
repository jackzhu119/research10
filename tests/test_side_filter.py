import unittest,itertools
import numpy as np
from side_filter import filter_bank,erase_pairing,margins,channel
class SideFilter(unittest.TestCase):
    def test_brute(self):
        strings=np.array(list(itertools.permutations(range(4))))
        donors=strings[[0,0,4,19]]
        W=np.array([[.65,.35],[.1,.9]])
        pool=np.concatenate((donors,strings))
        prior=np.r_[np.full(len(donors),.5/len(donors)),np.full(len(strings),.5/len(strings))]
        for o in itertools.product(range(2),repeat=4):
            p,u,s,d=filter_bank(o,W,donors,r=2)
            a=prior.copy()
            for j,z in enumerate(o):
                true=np.bincount(pool[:,j],weights=a,minlength=4)/a.sum()
                np.testing.assert_allclose(p[j],true)
                q=a[len(donors):]
                np.testing.assert_allclose(u[j],np.bincount(strings[:,j],weights=q/q.sum()))
                a*=W[pool[:,j]//2,z]
            self.assertAlmostEqual(d[:,1].sum(),np.log(a.sum()/(2*a[len(donors):].sum())))
            self.assertGreaterEqual(d[:,1].sum()+np.log(2),-1.e-12)
            np.testing.assert_allclose(margins(u,2)[1],.5)
            e,_,_,_=filter_bank(o,W,erase_pairing(donors,2),r=2)
            np.testing.assert_allclose(margins(e,2)[0],margins(p,2)[0])
            np.testing.assert_allclose(margins(e,2)[1],.5)
    def test_escape(self):
        donor=np.arange(4).reshape(1,-1)
        p,u,s,d=filter_bank([0,1,1,0],np.eye(2),donor,r=2)
        self.assertAlmostEqual(d[:,1].sum(),-np.log(2))
        self.assertTrue(np.array_equal(p[2:],u[2:]))
        z,_,_,_=filter_bank([0,1,0,1],np.eye(2),donor,r=2)
        np.testing.assert_array_equal(p[:3],z[:3])
    def test_constant(self):
        a=channel(np.array([1,1,0,0]),np.zeros(4,int))
        donor=np.arange(4).reshape(1,-1)
        p,u,s,d=filter_bank([1]*4,a,donor,r=2)
        np.testing.assert_allclose(p,s)
        np.testing.assert_allclose(u,.25)
