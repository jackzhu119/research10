import numpy as np,unittest
from cmt_specific import feature,loss,learn,rank_correlate
from scipy.optimize import check_grad
class Specific(unittest.TestCase):
    def test_interaction(self):
        rng=np.random.default_rng(260)
        x=rng.normal(size=(26,2,3))
        y=x+rng.normal(size=(26,2,1))+rng.normal(size=(26,1,3))
        a,b=[feature(z.reshape(-1,6))[:,12:14]for z in (x,y)]
        np.testing.assert_allclose(a,b,atol=1e-12)
    def test_gradient(self):
        d=np.arange(12).reshape(4,3)/5;d[:,0]=1.
        y=np.array([2,0,2,1])
        err=check_grad(lambda z:loss(z,d,y)[0],lambda z:loss(z,d,y)[1],np.arange(9)*.01)
        self.assertLess(err,1.e-6)
        p=learn(d,y,d);self.assertEqual(p.shape,(4,3))
    def test_rank(self):
        x=np.array([[1.,1.,2.,4.]]).T
        self.assertAlmostEqual(rank_correlate(x,-x*x)[0,0],-1.)
