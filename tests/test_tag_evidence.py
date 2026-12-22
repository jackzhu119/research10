import unittest
import numpy as np
from scipy.linalg import subspace_angles,helmert
from sklearn.covariance import oas
from tag_evidence import measure,cca,FREQ,REGIONS,reference,av_cov

class TagTest(unittest.TestCase):
    def test_exact(self):
        rng=np.random.default_rng(191)
        x=rng.normal(size=(4,7,1000))
        x[:,0]=np.cos(2*np.pi*np.asarray(FREQ)[:,None]*np.arange(1000)/500)
        x[:,6]=x[:,5]
        s=cca(x)
        np.testing.assert_array_equal(s['joint'].argmax(1),np.arange(4))
        for i,row in enumerate(x):
            for j,r in enumerate(reference(1000,500,(1,2))):
                ref=np.cos(subspace_angles((row-row.mean(1,keepdims=True)).T,r.T)[-1])
                self.assertAlmostEqual(ref,s['joint'][i,j])
        a=av_cov(x);c,_=oas(x[0].T@helmert(7).T)
        np.testing.assert_allclose(a[0],c/np.trace(c),atol=1.e-10)
    def test_no_future(self):
        rng=np.random.default_rng(191)
        x=rng.normal(size=(8000,14))
        t=np.array([2500,6600]);ch=sum(REGIONS.values(),[])
        first=measure(x,t,ch)
        for sec,name in [(-2,'before'),(0,'instruction'),(2.5,'action')]:
            u=x.copy();u[2500+int(sec*500):]*=-20.
            changed=measure(u,t,ch)
            for f,y in first.items():
                if name in f:np.testing.assert_allclose(changed[f][0],y[0])
