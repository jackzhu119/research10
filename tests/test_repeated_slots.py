import unittest
from fractions import Fraction
from itertools import combinations,product
import numpy as np
from repeated_slots import expected,lookup,keys,order,combined
from count_ledger import pairs,rate


class TestRepeatedSlots(unittest.TestCase):
    def test_exact(self):
        for B,R,h in [(3,2,3),(2,3,4),(4,1,1),(3,2,2)]:
            C=B*R
            y=np.tile([1,0],C)
            b=np.arange(C*2)//(2*R)
            u=keys(b,np.tile([7,4],C))
            for mode in ['event','round','block']:
                rounds=list(combinations(range(C),h))
                if mode=='round':masks=zip(rounds,rounds)
                if mode=='event':masks=product(rounds,rounds)
                if mode=='block':
                    if h%R:continue
                    masks=[(a,a)for a in [np.flatnonzero(np.isin(np.arange(C)//R,j))
                                    for j in combinations(range(B),h//R)]]
                count=0;support=0;auc=0
                for p,n in masks:
                    t=np.zeros(len(y),bool)
                    t[2*np.asarray(p)]=True;t[2*np.asarray(n)+1]=True
                    a,d,c=lookup(np.where(t,-1,y),u,2,1)
                    ranks=order(a,d)
                    k,w,z=pairs(y[t],ranks,np.zeros(t.sum(),int))
                    support+=Fraction(int(sum(c>0)),int(t.sum()))
                    auc+=Fraction(int(2*w+z),int(2*k))
                    count+=1
                self.assertEqual(expected(B,R,2,1,h,h,mode),(support/count,auc/count))

    def test_ties(self):
        a=np.array([0,2,1,2,1,1])
        b=np.array([3,4,2,2,6,1])
        q=order(a,b)
        np.testing.assert_array_equal(q,[0,2,2,3,1,3])
        x=np.array([8,2,1,-3,5,-3])
        np.testing.assert_array_equal(combined(q,x),[1,4,3,5,2,5])
        z=keys(['A','A','A','B'],[7,7,7,7])
        p,d,c=lookup([1,0,-1,-1],z,12,2)
        np.testing.assert_array_equal(c,[2,0])
        np.testing.assert_array_equal(p/d,[.5,1/6])

    def test_fail(self):
        for args in [(2,3,2,1,3,2,'round'),(2,2,2,1,1,1,'block'),(3,2,2,1,6,6,'event')]:
            with self.assertRaises(ValueError):expected(*args)
        with self.assertRaises(ValueError):lookup([0,1],['A','B'],12,2)
        with self.assertRaises(ValueError):combined([1,2],[np.nan,1])


if __name__=='__main__':unittest.main()
