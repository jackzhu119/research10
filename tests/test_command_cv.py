import unittest
from itertools import permutations
from collections import Counter
from math import factorial
from fractions import Fraction
import numpy as np
from sklearn.model_selection import GroupKFold
from command_cv import allocation,expectation,fold_sizes,shuffle_control


class TestCommandCV(unittest.TestCase):
    def test_marginals(self):
        for n,k in [(5,2),(6,5),(7,3)]:
            a=Counter();b=Counter()
            for p in permutations(range(n)):
                off=0
                for h in fold_sizes(n,k):
                    x=tuple(sorted(p[off:off+h]))
                    a[x]+=1;b[x]+=h
                    off+=h
            w=list(expectation(n,k))
            for s,r,c in w:
                self.assertEqual(r,Fraction(a[s],k*factorial(n)))
                self.assertEqual(c,Fraction(b[s],n*factorial(n)))
            self.assertEqual(sum(r for s,r,c in w),1)
            self.assertEqual(sum(c for s,r,c in w),1)
            self.assertEqual(len(w),len(a))

    def test_sizes(self):
        for n in [6,10,35]:
            y=np.tile([1,0,0,1,0,0],n)
            label=np.arange(len(y))//6
            run=label%3
            z=allocation(label,432)
            q=shuffle_control(y,run,z,500)
            ref=GroupKFold(n_splits=5,shuffle=True,random_state=432)
            for j,(tr,te)in enumerate(ref.split(y,y,label)):
                np.testing.assert_array_equal(te,np.flatnonzero(z==j))
                for b in np.unique(run):
                    for v in (0,1):
                        f=(run==b)&(y==v)
                        self.assertEqual((f&(z==j)).sum(),(f&(q==j)).sum())
            np.testing.assert_array_equal(q,shuffle_control(y,run,z,500))

    def test_bad(self):
        for cmd in [[1,2],[.1,.2,.3,.4,.5],[None]*5]:
            with self.assertRaises(ValueError):allocation(cmd,4)
        with self.assertRaises(ValueError):shuffle_control([0,0],[0,0],[0,1],5)


if __name__=='__main__':unittest.main()
