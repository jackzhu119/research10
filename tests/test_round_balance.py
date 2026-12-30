"""Small exact enumeration, independent of the solver's bin recursion."""
import unittest
from itertools import product,combinations_with_replacement
from collections import Counter
from fractions import Fraction
import numpy as np
from round_balance import (balanced,fixed,intact,deviation,stable_floor,assign,BudgetExceeded)


def brute(blocks,f):
    H=sum(blocks)
    start=np.cumsum((0,)+blocks)
    best={};gap=None
    for z in product(range(f),repeat=H):
        counts=tuple(z.count(j)for j in range(f))
        if min(counts)==0:continue
        loss=sum(int(j-i)for i,j in zip(start,start[1:])if len(set(z[i:j]))>1)
        best[counts]=min(best.get(counts,H),loss)
        if not loss:
            d=Fraction(max(abs(v*f-H)for v in counts),f)
            gap=d if gap is None else min(d,gap)
    return best,gap


def exhaustive():
    shapes=cases=whole=0
    for B in (1,2,3,4,5):
        for w in combinations_with_replacement(range(1,5),B):
            if sum(w)>8:continue
            for F in (2,3):
                if sum(w)<F:continue
                z,g=brute(w,F);shapes+=1
                for loads,minloss in z.items():
                    plan=fixed(w,loads,706)
                    if minloss!=plan.exposed:raise ArithmeticError((w,loads,minloss,plan.exposed))
                    cases+=1
                if B>=F:
                    a=intact(w,F,706);whole+=1
                    if a.gap!=g or a.exposed:raise ArithmeticError('No-split optimum mismatch')
    return shapes,cases,whole


class TestRoundBalance(unittest.TestCase):
    def test_exhaustive(self):
        n,m,w=exhaustive()
        self.assertGreater(m,500)
        self.assertGreater(n,50)
        self.assertGreater(w,45)

    def test_equal(self):
        for b,r,f in product(range(5,12),range(1,8),range(2,6)):
            t=(r,)*b
            v=balanced(b*r,f);plan=fixed(t,v)
            a=intact(t,f)
            self.assertEqual(plan.exposed,sum(j%r for j in v))
            self.assertFalse(a.split)
            self.assertEqual(a.gap,r*deviation(balanced(b,f)))
            held=[0]*f
            for i in plan.split:
                for j in plan.folds[i]:held[j]+=1
            for j,h in enumerate(v):
                fraction,auc=stable_floor(r,h)
                self.assertEqual(fraction,Fraction(held[j],h))
                self.assertEqual(auc,1-Fraction((h-held[j])**2,2*h*h))
        self.assertEqual(stable_floor(5,12),(Fraction(1,6),Fraction(47,72)))

    def test_remap(self):
        ids=np.array(['b','a','c','a','c','b','c'])
        w=[2,2,3];q=fixed(w,[3,4])
        out=assign(ids,q)
        for j,tag in enumerate('abc'):
            np.testing.assert_array_equal(out[ids==tag],q.folds[j])
        with self.assertRaises(ArithmeticError):assign(ids[1:],q)

    def test_errors(self):
        with self.assertRaises(ValueError):intact([6,6],3)
        with self.assertRaises(ValueError):fixed([1,3,4],[3,4])
        with self.assertRaises(ValueError):fixed([1,1,2],[2,2.1])
        with self.assertRaises(ValueError):balanced(4,5)
        with self.assertRaises(BudgetExceeded):fixed([1,2,4],[3,4],budget=0)


if __name__=='__main__':unittest.main()
