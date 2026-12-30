"""Unrounded scalar finite differences and worst linear directions."""
from itertools import product
import unittest
import numpy as np
from personal_quiet import tangent,load_cov
from power_state import powers,features
from rest_mdm import normalize
from portable_masks import unpack
from rounding_margin import radius,certify
from directional_margin import log_divided,directional,moments,csp_grad


def toy(kind,d,gen,flat=False):
    a=gen.normal(size=(9,d,d+2))*gen.uniform(.02,3,size=(9,d,1))
    v=normalize(a@a.swapaxes(1,2));v[0]=np.eye(d)/d
    if flat:v[1]=np.diag([1.]+[0.]*(d-1))
    if kind=='tangent':
        q=gen.normal(size=(d,d))
        h=np.eye(d)if flat else(q@q.T/d+np.eye(d))
        u=np.r_[h[np.triu_indices(d)],gen.normal(size=d*(d+1)//2+1)]
    else:
        u=gen.normal(size=4*d+5)
    return v,u


def value(kind,x,h):
    a,w,b=unpack(kind,x.shape[-1],h)
    f=tangent(load_cov(normalize(x)),a)if kind=='tangent'else features(powers(normalize(x),a))
    return f@w+b


def gradient(kind,x,packed):
    v=normalize(x);h,w,b=unpack(kind,v.shape[-1],packed)
    if kind=='csp':
        g,p=csp_grad(h,v,w);f=features(p);gh=g.reshape(len(v),-1)
    else:
        c=load_cov(v)
        f=tangent(c,h);gh=moments(h,c,w)[0]
    return np.column_stack([gh,f,np.ones(len(v))])


class TestDirectional(unittest.TestCase):
    def test_equal_eigenvalues(self):
        lam=np.array([[.5,.5,.5,1.,1.]])
        v=log_divided(lam)
        np.testing.assert_allclose(v[0,:3,:3],2.)
        np.testing.assert_allclose(v[0,:3,3:],2*np.log(2))
        np.testing.assert_array_equal(v,v.transpose(0,2,1))

    def test_jacobian(self):
        gen=np.random.default_rng(710)
        for k,d,z in product(('tangent','csp'),(4,6,7),(True,False)):
            x,raw=toy(k,d,gen,z)
            g=gradient(k,x,raw)
            for u in np.eye(len(raw)):
                eps=2e-6
                fd=(value(k,x,raw+eps*u)-value(k,x,raw-eps*u))/(2*eps)
                np.testing.assert_allclose(g@u,fd,atol=2.e-7,rtol=2.e-6)

    def test_corners(self):
        gen=np.random.default_rng(711)
        for k,d,z,dt in product(('tangent','csp'),(4,5,6,7),(True,False),(np.float16,np.float32)):
            x,raw=toy(k,d,gen,z);names=tuple('ABCDEFGH'[:d+1])
            u=raw.astype(dt)
            a,prev,dec=certify(k,u,x,names)
            f,env,stable=directional(k,u,x,names)
            np.testing.assert_array_equal(a,f)
            self.assertTrue((env<=prev).all()and stable[dec].all())
            g=gradient(k,x,u)
            corners=gen.choice([-1.,1.],size=(25,len(raw)))
            extreme=np.where(g>=0,1.,-1.)
            for sign in np.concatenate([corners,extreme,-extreme]):
                y=value(k,x,u.astype(float)+sign*radius(u))
                self.assertTrue((abs(y-f)<=env).all())
                self.assertTrue(((y>0)==(f>0))[stable].all())

    def test_ineligible(self):
        x=np.stack([np.diag([1.,0,0,0]),np.eye(4)/4])
        names=tuple('ABCDE')
        h=np.eye(4)
        for k in ('tangent','csp'):
            if k=='tangent':
                h[0,0]=0
                a=np.r_[h[np.triu_indices(4)],np.ones(11)]
            else:
                h[:,0]=[1e-12,1,1,1]
                a=np.r_[h.ravel(),np.zeros(5)]
            f,env,ok=directional(k,a.astype('float32'),x,names)
            self.assertFalse(ok[0])
            self.assertFalse(np.isnan(env).any())
            with self.assertRaises(ValueError):directional(k,a,x,names)


if __name__=='__main__':unittest.main()
