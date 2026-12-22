import unittest
from kinematic_align import *
class Alignment(unittest.TestCase):
    def test_cross(self):
        rng=np.random.default_rng(272)
        x=rng.normal(size=(10,4,2,9,2));x[[1,3],1,1]=np.nan
        q=cross(x)
        agree=[];size=[]
        for b in range(10):
            for j in range(4):
                for k in range(2):
                    v=x[b,j,k]
                    if not np.isfinite(v).all():continue
                    u=np.nanmean(x[np.arange(10)!=b,j,k],0)
                    agree.append(np.sum(u*v));size.append(np.sum(v*v))
        self.assertAlmostEqual(q['cross'],sum(agree))
        self.assertAlmostEqual(q['reliability'],sum(agree)/sum(size))
        self.assertEqual(q['used'],78)
        self.assertAlmostEqual(cross(np.tile(x[0],(10,1,1,1,1)))['reliability'],1.)
    def test_opposite(self):
        c=np.array([100*i+10*j+d for i in (1,2)for j in (1,2)for d in (1,2,3,4)])
        labels=np.tile(c,30)
        a,n=directions(labels[:,None],np.arange(480)//48,labels,3)
        np.testing.assert_allclose(a,-1.);np.testing.assert_array_equal(n,np.full((10,4,4),3))
