import itertools
import unittest
import numpy as np
from tree_units import fixed_units


def labelled(seq):
    count=[1+seq.count(i)for i in range(len(seq)+2)]
    for v in seq:
        u=count.index(1)
        yield u,v
        count[u]-=1;count[v]-=1
    yield tuple(i for i,c in enumerate(count)if c)


def brute(edges,n,m):
    if n%m:return []
    out=[]
    for cut in itertools.combinations(range(n-1),n//m-1):
        g=list(range(n))
        for t,(a,b) in enumerate(edges):
            if t not in cut:
                u,v=g[a],g[b]
                g=[v if k==u else k for k in g]
        if all(g.count(i)==m for i in g):out.append(g)
    return out


class FixedTree(unittest.TestCase):
    def test_exhaustive(self):
        count=0
        for n in range(2,7):
            for seq in itertools.product(range(n),repeat=n-2):
                e=list(labelled(seq))
                for m in range(1,n+1):
                    ref=brute(e,n,m)
                    got=fixed_units(e[::-1],m)
                    self.assertLessEqual(len(ref),1)
                    self.assertEqual(bool(ref),got is not None)
                    if ref:self.assertTrue(np.array_equal(np.equal.outer(got,got),np.equal.outer(ref[0],ref[0])))
                count+=1
        self.assertEqual(count,1441)

    def test_reject(self):
        for e in ([(0,0)],[(0,1),(1,0)],[(0,2)],[(0.,1.)],[(1,2),(2,1)],[(0,-1)]):
            with self.assertRaises(ValueError):fixed_units(e,2)
        for m in [0,-1,2.,True]:
            with self.assertRaises(ValueError):fixed_units([(0,1)],m)
        self.assertIsNone(fixed_units([(0,1),(0,2),(0,3)],2))
        self.assertEqual(fixed_units(np.empty((0,2),int),1).tolist(),[0])
