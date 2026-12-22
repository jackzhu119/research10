import unittest
import numpy as np
import pandas as pd
from thapa_classify import lda,features,lag_indices,assess,G,WINDOWS
class TestNativeLDA(unittest.TestCase):
    def test_normalization(self):
        r=np.random.default_rng(241)
        a=r.normal(size=(36,12));b=r.normal(size=(13,12));y=np.arange(36)%4
        mult=np.arange(12)+2;delta=r.integers(-20,20,12)
        x=lda(a,y,b)
        np.testing.assert_allclose(x,lda(a*mult+delta,y,b*mult+delta),atol=1e-12)
        np.testing.assert_allclose(x[:1],lda(a,y,b[:1]),atol=1e-12)
        np.testing.assert_equal(lda(a*0,y,b),np.zeros_like(x))
        with self.assertRaises(ValueError):lda(a,y%3,b)
    def test_support(self):
        a=np.arange(5*5*3*5,dtype=float).reshape(5,5,3,5);b=a.mean(-1)
        x=features(a,b)
        np.testing.assert_allclose(x[...,:5].mean(-1),0)
        np.testing.assert_equal(x[:,0],features(a,b,True)[:,0])
        a[:,3:]+=5
        np.testing.assert_equal(x[:,:3],features(a,b)[:,:3])
    def test_previous(self):
        x=pd.DataFrame(dict(person=1,day=2,run=[1,1,1,1,2,2],segment=[0,0,1,1,0,0],
           y=[0,1,2,3,0,1],previous=[-1,0,-1,2,-1,0],trial=[1,2,4,5,1,2]))
        z=np.tile(np.eye(4)[x.y,None,None,:],(1,len(G),len(WINDOWS),1))
        np.testing.assert_equal(lag_indices(x),[1,3,5])
        a=pd.DataFrame(assess(x,z,'test'))
        self.assertTrue((a.accuracy==a.which.isin(['current','adjacent'])).all())
        x.loc[3,'trial']=8
        with self.assertRaises(ValueError):lag_indices(x)
if __name__=='__main__':unittest.main()
