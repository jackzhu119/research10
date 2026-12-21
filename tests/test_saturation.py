import unittest
from itertools import product
from collections import defaultdict
import numpy as np
from saturation import invert,subset
from weight_class import Class,EMPTY,weights
from test_weight_class import literal

def check(test,n,L):
    group=defaultdict(lambda:EMPTY)
    for y in range(1<<(len(n)-1)):
        p=literal(n[:-1],y,L),literal(n,y,L)
        group[p]=group[p].absorb(Class(1,y,y))
    for (f,g),truth in group.items():
        got=invert(n,L,np.array(f),np.array(g))
        test.assertEqual(got.aliases,truth,(n,L,got,truth,f,g))
        test.assertEqual(got.aliases.count,got.subsets<<got.free)

class Saturation(unittest.TestCase):
    def test_all_short(self):
        for t in range(1,5):
            for seq in product((2,3,4),repeat=t+1):
                for L in range(2,9):check(self,seq,L)
    def test_long(self):
        rng=np.random.default_rng(734)
        for i in range(85):
            t=rng.integers(6,10)
            check(self,rng.integers(2,10,size=t),int(rng.integers(2,23)))
        for L in [4,7,16,55]:check(self,[2]*11,L)
    def test_subset(self):
        self.assertEqual(subset([5,2,3,7],5),Class(2,7,0))
        self.assertEqual(subset([4,1,4],5),Class(2,7,2))
        with self.assertRaises(ValueError):invert([1,2,3],5,*weights([1,2,3],0,5))
