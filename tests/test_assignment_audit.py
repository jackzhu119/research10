import unittest
from itertools import permutations
from math import factorial
import numpy as np
from assignment_audit import assignment_tail


class Tail(unittest.TestCase):
    def test_mass(self):
        x=np.zeros((10,10),int)
        self.assertEqual(assignment_tail(x)['equal'],1)
        self.assertEqual(assignment_tail(x)['p'],1)
        a=assignment_tail(np.eye(8,dtype=int))
        self.assertEqual(a['at_least'],1)
        self.assertEqual(a['allocations'],factorial(8))
        self.assertEqual(a['p'],1/factorial(8))

    def test_small(self):
        rng=np.random.default_rng(741)
        for n in range(1,8):
            for k in (1,2,4):
                a=rng.integers(-7,9,(n,k))[:,np.arange(n)%k]
                a*=rng.integers(1,90,(n,1))
                hist=np.array([a[np.arange(n),p].sum()for p in permutations(range(n))])
                for mode in (False,True):
                    b=assignment_tail(a,mode)
                    scale=factorial(n)//b['allocations']
                    self.assertEqual(b['at_least']*scale,(hist>=a.trace()).sum())
                    self.assertEqual(b['equal']*scale,(hist==a.trace()).sum())

    def test_bad(self):
        for r in ([],np.ones((1,1)),np.ones((1,2),int)):
            with self.assertRaises(ValueError):assignment_tail(r)
