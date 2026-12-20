from unittest import TestCase
import numpy as np
from burg_attribution import amplitude,terms,scale_band,decompose,CUTS
from rekernel import independent

class Gradient(TestCase):
    def test_forward(self):
        rng=np.random.default_rng(55)
        x=rng.normal(size=(2,3,840)).cumsum(-1)
        a,g=amplitude(x)
        expected=np.array([np.mean([np.sqrt(independent(u[t:t+160],1)) for t in range(0,681,40)]) for u in x.reshape(-1,840)])
        np.testing.assert_allclose(a.ravel(),expected,rtol=1e-10,atol=1e-10)
        np.testing.assert_allclose(g.sum(-1),0,atol=1e-10)
        np.testing.assert_allclose((x*g).sum(-1),a,atol=1e-9)
        v=amplitude(x*-7+21,False)
        np.testing.assert_allclose(v,7*a,rtol=1e-9)
    def test_finite_direction(self):
        r=np.random.default_rng(37)
        x=r.normal(size=(3,4,840))
        x[:,1,:]+=np.sin(np.arange(840)*.077)*2
        a,g=amplitude(x)
        h=1e-4
        for d in [r.normal(size=x.shape),np.eye(840)[152],np.eye(840)[80],np.eye(840)[-1]]:
            df=(amplitude(x+h*d,False)-amplitude(x-h*d,False))/(2*h)
            np.testing.assert_allclose(df,(d*g).sum(-1),rtol=3e-5,atol=1e-8)
        part=terms(x,g,'fourier')
        for i,(lo,hi) in enumerate(zip(CUTS,np.r_[CUTS[1:],np.inf])):
            def f(u):return amplitude(scale_band(x,lo,hi,np.exp(u)),False)
            np.testing.assert_allclose((f(h)-f(-h))/(2*h),part[...,i],atol=5e-9,rtol=2e-6)
        a,q,r,low=decompose(x)
        np.testing.assert_allclose(q.sum(-1),r.sum(-1),atol=1e-10)
    def test_overlap(self):
        x=np.random.default_rng(77).normal(size=840)
        a,g=amplitude(x)
        w=np.zeros_like(g)
        for t in range(0,681,40):w[t:t+160]+=amplitude(x[t:t+160])[1]/18
        np.testing.assert_allclose(g,w,atol=1e-12)
