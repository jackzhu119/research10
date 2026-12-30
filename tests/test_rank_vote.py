import unittest,numpy as np
from rank_vote import ballot


class RankBallot(unittest.TestCase):
    def test_identity_and_monotone_scales(self):
        rng=np.random.default_rng(645)
        for n in [1,3,18,60,110,180]:
            s=rng.integers(-2,3,size=(3,n))
            a=rng.integers(0,2,size=(n,11))
            f=rng.permutation(n)%5
            b=ballot(a,s,f)
            m=ballot(a,(s**3)*(f+2)+100*f,f)
            for key in b:np.testing.assert_array_equal(b[key],m[key])
            for j in range(a.shape[1]):
                left,right=np.where((a[:,j,None]>a[:,j])&(f[:,None]==f))
                direct=np.sign(s[:,left]-s[:,right]).sum(1)
                np.testing.assert_array_equal(b['excess'][:,j],direct)
                self.assertEqual(b['pairs'][j],len(left))
            np.testing.assert_allclose(b['credit'].sum(1),1)

    def test_zero_support_marks_ties(self):
        a=np.eye(3)
        b=ballot(a,[[3,2,1]],[0,1,2])
        np.testing.assert_array_equal(b['pairs'],0)
        np.testing.assert_allclose(b['credit'],1/3)
        for s,f in [([1,2,3],[0,1,2]),([[1,2,3]],[0]),([[1,np.nan,3]],[0,1,2])]:
            with self.assertRaises(ValueError):ballot(a,s,f)
