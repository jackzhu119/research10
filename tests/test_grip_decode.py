import unittest
import numpy as np
import pandas as pd
from scipy.special import log_softmax
from grip_decode import objective,fit,priorlog,old_present,folds
class TestQuotaModel(unittest.TestCase):
    def test_prior_support(self):
        a=np.array([[.5,.5,0.],[0.,0.,1.],[.1,.2,.7]])
        r=np.random.default_rng(170)
        d=r.normal(size=(3,3,3))
        y=np.array([0,2,0])
        w,gap=fit(d,y,priorlog(a))
        self.assertLess(gap,1e-10)
        p=np.exp(log_softmax(priorlog(a)+d@w,axis=-1))
        self.assertEqual(p[0,2],0.)
        self.assertEqual(p[1,2],1.)
        np.testing.assert_allclose(objective(w,d,y,priorlog(a))[1],np.zeros(3),atol=1e-6)
        with self.assertRaises(ValueError):fit(d,np.array([2,2,0]),priorlog(a))
    def test_folds(self):
        u=pd.DataFrame(dict(person=1,block=[1,1,2,2,3,3,3],position=[1,3,1,2,1,3,4]))
        np.testing.assert_equal(old_present(u),[0,0,0,1,0,0,1])
        for tr,te in folds(u):
            self.assertFalse(set(tr)&set(te))
            self.assertFalse(u.block[tr].gt(2).any())
if __name__=='__main__':unittest.main()
