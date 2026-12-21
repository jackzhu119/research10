import unittest
import numpy as np
from itertools import permutations,product
from bit_reference import bit,online,PARTITIONS,Binary
from marginal_reference import Marginal,raw
from native_signal import Axes

class BitTest(unittest.TestCase):
    def material(self):
        rng=np.random.default_rng(121)
        x=[rng.normal(size=(j,2)) for j in (8,6,9,10,5,4,8,9,5)]
        init=np.array([[.3,2.5],[-1.,.5]])
        return x,init
    def test_six(self):
        x,init=self.material()
        no=Marginal(4,12,init)
        for a in x[:4]:no.consume(a)
        for route in ('HH','HV'):
            sums=set()
            for order in permutations([1,2,3,4]):
                s=Axes(init,route,length=12)
                for a,y in zip(x[:4],order,strict=True):s.consume(y,a)
                m=raw(s.affine());sums.add(tuple(m.ravel().round(10)))
                for k in PARTITIONS:
                    w=Binary(route,12,init,k)
                    for a,y in zip(x[:4],bit(k,order),strict=True):w.consume(a,y)
                    np.testing.assert_allclose(w.moments(),m if k=='axis' else no.moments(),atol=1e-11)
            self.assertEqual(6,len(sums))
    def test_brute(self):
        x,init=self.material();fixed=[1,3,2,4,2,3,4,1,2]
        orders=np.array([a+b for a,b in product(permutations([1,2,3,4]),repeat=2)])
        for route in ['HH','HV']:
            for k in PARTITIONS:
                values=bit(k,fixed)
                a,m,sub,singular=online(route,12,init,k,x,values)
                self.assertFalse(sub[4:].any() or singular.any())
                b=bit(k,orders)
                for j in range(4,9):
                    records=[]
                    for labels in orders[(b[:,:j]==values[:j]).all(1)]:
                        s=Axes(init,route,length=12)
                        for q,t in zip(x[:j],labels[:j],strict=True):s.consume(t,q)
                        records.append(raw(s.affine()))
                    np.testing.assert_allclose(m[j],np.mean(records,axis=0),atol=1e-11)
    def test_invalid(self):
        x,init=self.material();q=Binary('HH',9,init)
        with self.assertRaises(ValueError):q.consume(x[0],2)
        with self.assertRaises(ValueError):bit('axis',[0])
        with self.assertRaises(ValueError):Binary('HH',9,init,'named')
