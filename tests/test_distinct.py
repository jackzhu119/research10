import unittest
import numpy as np
from scipy.optimize import check_grad
from choice_logit import histories,fit,logp,loss
from thapa_history import recency
class HistTest(unittest.TestCase):
    def test_ages(self):
        y=np.array([0,1,2,2,3,2,2,3,2])
        lag,rank,count,seen=histories(y,4)
        np.testing.assert_equal(lag[5],[5,4,2,1])
        np.testing.assert_equal(rank[5],[3,2,1,0])
        np.testing.assert_equal(count[5],[1,1,2,1])
        np.testing.assert_equal(seen,[0,1,2,3,3,4,4,4,4])
        for i in range(4,len(y)):
            np.testing.assert_equal(rank[i],recency(y[:i])@np.arange(4))
        for a,b in zip(histories(y,4),histories(y[:6],4)):
            np.testing.assert_equal(a[:6],b)
    def test_gradient(self):
        x=np.random.default_rng(205).normal(size=(15,4,7));y=np.arange(15)%4
        w=np.arange(7)*.2
        self.assertLess(check_grad(lambda w:loss(w,x,y)[0],lambda w:loss(w,x,y)[1],w),1e-5)
        b,e=fit(x,y)
        self.assertLess(e,1e-9)
        a=logp(x,b)
        np.testing.assert_allclose(np.exp(a).sum(1),1.)
        np.testing.assert_allclose(a,logp(x+x[:,:1],b))
if __name__=='__main__':unittest.main()
