import unittest
from pause_source import windows,ORDER,FS
from pause_eval import reduce_cov
from mi_four import covs
from wide_source import filtering
import numpy as np

class TestTiming(unittest.TestCase):
    def test_support(self):
        rng=np.random.default_rng(210)
        data=rng.normal(size=(len(ORDER),5000))
        marks=np.array([1000,4500])
        a,b,ok=windows(data,marks)
        self.assertTrue(ok[0].all());self.assertFalse(ok[1,-1])
        data[:,4000:]=1.e6
        c,d,_=windows(data,marks)
        np.testing.assert_array_equal(c[0,:6],a[0,:6]);np.testing.assert_array_equal(d[0,:6],b[0,:6])
    def test_matrix_form(self):
        x=np.random.default_rng(12).normal(size=(15,19,500))
        x=filtering(x,FS,(8.,30.));x-=x.mean(2,keepdims=True)
        q=x@x.transpose(0,2,1)/FS
        tr=np.arange(15)<10
        for mode in [True,False]:
            z,P=reduce_cov(q,tr,mode)
            np.testing.assert_allclose(z,covs(P@x),atol=1.e-10)
            altered=q.copy();altered[~tr]*=1.e5
            np.testing.assert_array_equal(P,reduce_cov(altered,tr,mode)[1])
