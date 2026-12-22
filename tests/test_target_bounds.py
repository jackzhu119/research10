import unittest
import itertools
import numpy as np
from target_bounds import first,matching,graph,widest,dual,recognize

class TimedTests(unittest.TestCase):
    def test_edges(self):
        inf=np.inf
        self.assertEqual(first([4,5,inf],3,2),(1/3,2/3))
        self.assertEqual(dual([4,5,inf],[4,4,4],1)[0],1)
        self.assertEqual(widest([1,inf],[inf,1]),inf)
        self.assertEqual(dual([1,1],[1,1],0)[0],0)
        self.assertEqual(dual([1,1],[1,1],1)[0],2)
        self.assertEqual(dual([2,2],[1,1],1)[0],0)
        with self.assertRaises(ValueError):first([1,2],2,0)
        with self.assertRaises(ValueError):recognize([1],[2],1,(1,2))
    def test_small(self):
        for n in range(1,4):
            rows=list(itertools.combinations_with_replacement([0,1,3,np.inf],n))
            for x,y in itertools.product(rows,repeat=2):
                z=widest(x,y)
                def dist(s,t):return np.inf if not np.isfinite(s+t) else abs(s-t)
                p=[[dist(a,b) for a,b in zip(x,w)] for w in itertools.permutations(y)]
                self.assertEqual(max(min(q) for q in p),z)
                for d in range(5):
                    k=dual(x,y,d)[0]
                    self.assertEqual(k,min(sum(v<d for v in q) for q in p))
                    self.assertEqual(k,graph(x,y,d))
                    self.assertEqual(k,n-len(matching(x,y,d)[0]))
                    self.assertEqual(k>0,d>z)
    def test_random(self):
        rng=np.random.default_rng(200)
        for _ in range(100):
            n=rng.integers(2,40)
            x=rng.choice([0,1,2,3,9,12,np.inf],n)
            y=rng.choice([0,1,3,5,12,np.inf],n)
            d=rng.integers(1,15)
            k,w=dual(x,y,d)
            self.assertEqual(k,dual(y,x,d)[0])
            self.assertEqual(k,graph(x,y,d))
            self.assertEqual(k,n-len(matching(x,y,d)[0]))
            self.assertEqual(k>0,d>widest(x,y))
