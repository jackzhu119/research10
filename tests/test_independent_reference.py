import unittest
from itertools import product
import numpy as np
from independent_reference import Independent
from marginal_reference import Marginal,raw
from native_signal import Axes
class RandomSign(unittest.TestCase):
    def test_enumeration(self):
        rng=np.random.default_rng(124)
        q=[rng.normal(size=(n,2)) for n in [4,2,3,7,2,9,4,10]]
        init=np.array([[0.,1.],[-1.,4.]])
        for L in [3,9,50]:
            a=Independent(L,init)
            for i,x in enumerate(q,1):
                a.consume(x)
                bank=[]
                for y in product((1,2),repeat=i):
                    s=Axes(init,'HH',L)
                    for k,v in zip(y,q[:i],strict=True):s.consume(k,v)
                    bank.append(raw(s.affine()))
                np.testing.assert_allclose(a.moments(),np.mean(bank,axis=0),atol=1e-12)
    def test_distinguishable(self):
        init=np.array([[1.,2.]])
        a=Marginal(2,13,init);b=Marginal(2,13,init);c=Independent(13,init)
        for i,n in enumerate([4,3,7,2,9,4]):
            x=(i+np.arange(n)**2)[:,None]
            for q in [a,b,c]:q.consume(x)
            if i==2:b.finish_group()
        self.assertEqual(3,len({tuple(q.moments().ravel()) for q in [a,b,c]}))
