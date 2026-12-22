import unittest
from itertools import product
from collections import Counter
import numpy as np
from three_swaps import chain,law,counts

class SwapTables(unittest.TestCase):
    def test_ordered_pairs(self):
        for m,s in [(1,3),(2,2)]:
            exact=chain(m,[s])[s]
            brute=Counter()
            for j in product(range(3*m),repeat=2*s):
                a=[0,1,2]*m
                for x,y in zip(j[::2],j[1::2]):a[x],a[y]=a[y],a[x]
                brute[tuple(counts(a).ravel())]+=1
            self.assertEqual(brute,exact)
    def test_match(self):
        q=law(4)
        self.assertAlmostEqual(q['half']@q.match,q.tilt@q.match)
        self.assertGreater(abs(q['half']-q.tilt).sum(),0)
