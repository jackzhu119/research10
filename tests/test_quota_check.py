import unittest,itertools
import numpy as np
from quota_check import bounds


class TestQuota(unittest.TestCase):
    def test_balance(self):
        q=bounds(50,50,[[33,0],[11,56]])
        self.assertEqual(q['before_gap']['low'],.34)
        self.assertEqual(q['after_gap']['high'],.12)
        self.assertEqual(q['absolute_gap_reduction'],dict(low=.22,high=.22,sign='positive'))
        self.assertEqual(q['ba_change'],dict(low=-.11,high=.11,sign='undetermined'))

    def test_unbalanced(self):
        q=bounds(18,27,[[22,0],[3,20]])
        self.assertEqual(q['absolute_gap_reduction']['sign'],'undetermined')
        self.assertEqual(q['before_gap']['sign'],'undetermined')
        self.assertEqual(q['after_gap']['sign'],'undetermined')

    def test_fixed(self):
        for n in [1,5,19]:
            for r in [1,7,29]:
                for c in [0,1,n+r]:
                    q=bounds(n,r,[[n+r-c,0],[0,c]])
                    self.assertEqual(q['absolute_gap_reduction']['sign'],'zero')
                    self.assertEqual(q['ba_change']['sign'],'zero')

    def test_every_mapping(self):
        # Enumerate full answer vectors with the original trial identities.
        n=5
        a=np.array(list(itertools.product([0,1],repeat=n)))[1:-1]
        for c in itertools.combinations_with_replacement(range(n+1),3):
            v=np.diff((0,*c,n))
            u=np.repeat(np.array([[0,0],[0,1],[1,0],[1,1]]),v,axis=0)
            for j in range(1,n):
                y=a[a.sum(1)==j]
                h=y[:,:,None]==u[None,:,:]
                r=(h*y[:,:,None]).sum(1)/j
                l=(h*(1-y[:,:,None])).sum(1)/(n-j)
                gap=r-l;ba=(r+l)/2
                z=np.c_[gap,abs(gap[:,0])-abs(gap[:,1]),ba[:,1]-ba[:,0]]
                got=bounds(n-j,j,v.reshape(2,2))
                np.testing.assert_allclose([list(got[k][s]for k in got)for s in ('low','high')],
                                           [z.min(0),z.max(0)],rtol=0,atol=1.e-14)

    def test_invalid_inputs(self):
        for z in [(3,0,[[3,0],[0,0]]),(1,1,[[0,1],[-1,2]]),(0,3,[[3,0],[0,0]]),
                  (1,1,[0,1,1,0]),(1,2,[[0,1],[1,0]]),(1,1,[[0,1.0],[1,0]]),
                  (1,True,[[1,0],[0,1]]),(1,1,[[0,1],[np.bool_(True),0]])]:
            with self.assertRaises(ValueError):bounds(*z)
