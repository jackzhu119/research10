import unittest
from itertools import permutations,product
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from translation import exact,center_prefix,slope,oof,alternatives
from quota import normalize

def enumeration(x,m,known=False):
    # Direct enumeration in independent feature space, unrelated to count DP.
    k=len(m);n=len(x);p=list(permutations(range(k)))
    seq=np.array([sum(t,())[:n] for t in product(p,repeat=(n+k-1)//k)])
    resid=x-m[seq]
    def weights(r):
        if known:r=r
        elif r.shape[1]>0:r=r-r.mean(axis=1,keepdims=True)
        return -.5*np.sum(r**2,axis=(1,2))
    def result(r):
        w=weights(r)
        return normalize(np.array([logsumexp(w[seq[:,-1]==j]) for j in range(k)]))
    return result(resid),result(resid[:,:-1])

class Exact(unittest.TestCase):
    def test_direct(self):
        rng=np.random.default_rng(8014)
        for k in [2,3,4,5]:
            m=rng.normal(size=(k,3));m-=m.mean(0);g=m@m.T
            x=rng.normal(size=(2*k,3))
            out=exact(x@m.T,g)
            for j in range(1,len(x)+1):
                expected,prior=enumeration(x[:j],m)
                np.testing.assert_allclose(out['prefix'][j-1],expected,atol=1.e-12)
                np.testing.assert_allclose(out['past'][j-1],prior,atol=1.e-12)
    def test_quadrature(self):
        m=np.array([-.8,-.2,1.]);x=np.array([1.3,.24,-.87,1.1])
        res=exact(np.outer(x,m),np.outer(m,m))
        for j in (1,2,3,4):
            w=np.zeros(3)
            for y in product(permutations(range(3)),repeat=(j+2)//3):
                i=list(sum(y,())[:j]);difference=x[:j]-m[i]
                f=lambda a:np.exp(-.5*np.sum((difference-a)**2))
                w[i[-1]]+=quad(f,-np.inf,np.inf,epsabs=1.e-12)[0]
            np.testing.assert_allclose(np.exp(res['prefix'][j-1]),w/w.sum(),atol=1.e-10)
    def test_translation_and_causality(self):
        rng=np.random.default_rng(71)
        for k in [2,3,4,5]:
            m=rng.normal(size=(k,7));m-=m.mean(0);g=m@m.T
            z=rng.normal(size=(3*k+1,k))
            a=exact(z,g);b=exact(z+rng.normal(size=k)*30,g)
            for key in a:
                np.testing.assert_allclose(a[key],b[key],atol=1.e-10)
                for j in [1,k,k+1,2*k+2]:
                    np.testing.assert_allclose(a[key][:j],exact(z[:j],g)[key],atol=1.e-12)
            c=alternatives(z,g,.17)
            self.assertEqual(np.ptp(c['exact'][0]),0.)
    def test_plugin(self):
        rng=np.random.default_rng(120)
        k=4;x=rng.normal(size=(8,3));m=rng.normal(size=(k,3));m-=m.mean(0)
        for name in ['previous','complete','inclusive']:
            u,v=center_prefix(x@m.T,m@m.T,name)
            for j in range(1,9):
                count={'previous':j-1,'inclusive':j,'complete':(j-1)//k*k}[name]
                d=x[:count].mean(0) if count else np.zeros(3)
                np.testing.assert_allclose(v[j-1],enumeration(x[:j]-d,m,True)[0],atol=1.e-12)
                np.testing.assert_allclose(u[j-1],normalize(-.5*((x[j-1]-d-m)**2).sum(1)),atol=1.e-12)
    def test_calibration(self):
        rng=np.random.default_rng(76);y=np.tile(np.arange(3),40)
        for x in [np.eye(3)[y]*50,np.zeros((len(y),3)),rng.normal(size=(len(y),3))]:
            a=slope(x,y)
            def cost(b):return -normalize(b*x)[np.arange(len(y)),y].sum()+b-np.log(b)
            b=minimize_scalar(cost,bounds=(1.e-8,3.),method='bounded')
            self.assertLessEqual(cost(a),b.fun+1.e-9)
            self.assertGreater(a,0.)
