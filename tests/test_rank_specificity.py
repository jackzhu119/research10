import unittest
import numpy as np
from scipy.optimize import check_grad
from rank_specificity import transform,linear,categorical,catloss,fit,log_softmax,data
class TestCyclic(unittest.TestCase):
    def test_orthogonal(self):
        g=np.random.default_rng(242)
        z=g.normal(size=(42,5,3));z-=z.mean(1,keepdims=True)
        y=g.integers(5,size=len(z))
        for b in [z,np.concatenate([z,z[...,:1]],axis=-1)]:
            a=transform(b,True);w=(b@a).reshape(-1,a.shape[-1])
            np.testing.assert_allclose(w.T@w/len(w),np.eye(3),atol=1e-12)
        u=linear(z,y,z,True)[2]
        q=z@np.array([[1.,1.,0],[0,3,0],[0,1,.5]])
        np.testing.assert_allclose(u,linear(q,y,q,True)[2],atol=1e-7)
    def test_cat(self):
        g=np.random.default_rng(243)
        y=g.integers(4,size=101)
        a=g.normal(size=(101,4,2));a-=a.mean(1,keepdims=True)
        b=g.integers(6,size=(101,4,2));b[100,0,0]=6
        gap,p=categorical(a[:100],y[:100],a,b[:100],b,[0,1])
        z=np.concatenate([a@transform(a[:100]),np.eye(7)[b[...,0]],np.eye(6)[b[...,1]]],axis=2)
        w,v=fit(z[:100],y[:100])
        np.testing.assert_allclose(p,log_softmax(z@w,axis=-1),atol=1e-6)
    def test_age_is_sufficient(self):
        y=np.random.default_rng(44).integers(9,size=(4,200))
        x,v=data(y);age=v[...,0];r=v[...,1]
        np.testing.assert_equal((age[...,None,:]<age[...,:,None]).sum(-1),r)
if __name__=='__main__':unittest.main()
