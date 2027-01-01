import unittest
from itertools import product
from fractions import Fraction
import numpy as np
from command_review import support
from review_alignment import review_probability,pair_probability,offsets,alternatives


class AlignmentTest(unittest.TestCase):
    def test_direct(self):
        rng=np.random.default_rng(740)
        for n in range(1,7):
            for rep in range(10):
                a=[rng.integers(-3,3,rng.integers(1,5)) for _ in range(n)]
                full=list(product(*a))
                p=[Fraction(0)for _ in a]
                for v in full:
                    for i,x in enumerate(v):
                        if x==max(v):
                            p[i]+=Fraction(1,v.count(x)*len(full))
                self.assertEqual(tuple(p),review_probability(a))
                b=np.array(full)
                g=b[:,:,None]-b[:,None,:]
                np.testing.assert_allclose(pair_probability(a),np.mean((g>0)+.5*(g==0),0))

    def test_repeats(self):
        a=[np.zeros(301+i)for i in range(16)]
        self.assertEqual(review_probability(a),(Fraction(1,16),)*16)
        self.assertEqual(review_probability([[1,1,2],[1],[2]]),
                         (Fraction(1,6),Fraction(0),Fraction(5,6)))

    def test_shift(self):
        rng=np.random.default_rng(753)
        for n in [1,5,25,260]:
            m=rng.normal(size=n)
            d=rng.integers(2,size=(n,7))
            d[~d.any(1),1]=1
            scores=np.stack([np.roll(m,i)@d for i in range(n)])
            np.testing.assert_allclose(offsets(m,d,1),support(scores,np.ones(n,int)),atol=1.e-13)

    def test_log(self):
        a=np.array([[1,2,0],[1002,1001,1003]],float)
        z=np.array([0,1])
        m,l=alternatives(a,z)
        np.testing.assert_allclose(m,[1.,2.])
        p=np.exp(a-a.max(1,keepdims=True))
        np.testing.assert_allclose(np.exp(-l),p[np.arange(2),z]/p.sum(1))

    def test_invalid(self):
        for x in ([],[[]],[[1,np.nan]],[[1,'str']],[[.4],[[2,3]]]):
            with self.assertRaises(ValueError):review_probability(x)
        for x,y,j in [([1],[[1,0]],2),([1,2],[[1,0]],1),([1],[[0,0]],0),
                      ([np.nan],[[1,0]],1),([1],[[1,.5]],1)]:
            with self.assertRaises(ValueError):offsets(x,y,j)
