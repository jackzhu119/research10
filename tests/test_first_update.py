from itertools import product
import unittest
import numpy as np
from native_signal import Axes
from first_update import Reader,Program,Bank,local_oracle

class PositionTest(unittest.TestCase):
    def test_reference(self):
        rng=np.random.default_rng(116)
        for d in [1,2]:
            conf=Program(d,58,54.6);w=2*d
            hist=Axes(route='H'*d,length=58)
            x=[rng.normal(size=(int(j),d)) for j in rng.integers(10,45,w+6)]
            y=np.r_[np.arange(w)+1,rng.integers(1,w+1,6)]
            y[w]=w
            f=[];z=[]
            for i,(q,k) in enumerate(zip(x,y,strict=True)):
                hist.consume(k,q)
                if i<w:continue
                mu,sd=hist.affine().T
                a=rng.normal(size=d)
                f.append(a)
                z.append(np.floor(np.clip(2047.5+54.6*(a-mu)/sd,204.75,3890.25)))
            dta=local_oracle(conf,x,y,f,z)
            self.assertTrue((dta[:,-1]==1).all())
            r=Reader(conf,{()},x[:w],y[:w])
            for i in range(6):
                p,n=r.observe(x[w+i],f[i],z[i])
                self.assertTrue((p[np.arange(i+1),y[w:w+i+1]-1]>0).all())
                if d==2:np.testing.assert_array_equal(p[:,2],p[:,3])
            if d==2:self.assertGreaterEqual(n,2)
            for seq in product(range(1,w+1),repeat=3):
                a=Bank(conf);s=a.seed(())
                for k,q in zip([*y[:w],*seq],x[:w+3],strict=True):s=a.update(s,k,a.add(q))
                c=Axes(route='H'*d,length=58)
                for k,q in zip([*y[:w],*seq],x[:w+3],strict=True):c.consume(k,q)
                np.testing.assert_allclose(a.affine(s),c.affine().T)
    def test_uniform_fallback(self):
        c=Program(1,20,30.)
        a=[np.array([[1.],[2.],[3.]])]*2
        r=Reader(c,{()},a,[1,2])
        p,n=r.observe(a[0],np.array([1.]),np.array([0.]))
        self.assertEqual(0,n)
        np.testing.assert_array_equal(p,[[.5,.5]])
    def test_half_screen_is_not_imputed(self):
        c=Program(1,20,30.)
        a=[np.array([[1.],[2.],[3.]])]*2
        r=Reader(c,{()},a,[1,2])
        p,n=r.observe(a[0],np.array([1.]),np.array([2047.5]))
        self.assertEqual(0,n)
