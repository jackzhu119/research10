import unittest
import numpy as np
from choice_projection import normalize,regression,spatial,separate,SIGNS
from scipy.special import log_softmax
class ProjectionTest(unittest.TestCase):
    def test_spatial(self):
        m=spatial()
        np.testing.assert_equal(m@np.ones(14),0)
        np.testing.assert_equal(m@m.T,1.25*np.eye(2))
        np.testing.assert_equal(normalize(np.ones(4)),np.zeros(4))
        x=np.array([[1,2,0,4],[4,9,-14,0]],float)
        np.testing.assert_allclose(normalize(x+99),normalize(10*x))
    def test_linear(self):
        g=np.random.default_rng(43);x=g.normal(size=(40,5,7));x-=x.mean(1,keepdims=True)
        d=g.normal(size=(7,14))
        a=regression(x,x@d)
        np.testing.assert_allclose(a,d,atol=1e-12)
        q=regression(x*1.e4,x@d)
        np.testing.assert_allclose(q*1.e4,d,atol=1e-12)
    def test_conditional(self):
        x=log_softmax(np.random.default_rng(20).normal(size=(4,3,10,4)),axis=-1)
        y=np.arange(4)
        for m in SIGNS.T:
            a,b=separate(x,y,m)
            np.testing.assert_allclose(a+b,np.stack([x[i,:,:,i]for i in y])+np.log(4),atol=1e-12)
if __name__=='__main__':unittest.main()
