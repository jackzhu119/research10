from itertools import combinations
import unittest
import numpy as np
from typing_cardinality import conditional,oracle,pairings,pair_scores


class RestrictionTests(unittest.TestCase):
    def test_all_small_ranks(self):
        for K in range(1,10):
            for r in range(1,K+1):
                for n in range(1,K-r+2):
                    distractors=[1]*(r-1)+[0]*(n-1)+[-1]*(K-r-n+1)
                    for k in range(1,K+1):
                        credits=[(0 if 1 in row else 1/(1+row.count(0)))for row in combinations(distractors,k-1)]
                        self.assertAlmostEqual(conditional(r,n,K,k),np.mean(credits),places=13)
        with self.assertRaises(ValueError):conditional(1,0,3,1)
        with self.assertRaises(ValueError):conditional(2,2,2,1)
        with self.assertRaises(ValueError):oracle(np.ones(3),0,1,np.array([False,True,True]))

    def test_paired_accounting(self):
        y=np.array([[1,2,3,1],[2,3,0,1]])
        p,w=pairings(y)
        s=np.random.default_rng(507).integers(-1,2,size=(2,4,4)).astype(float)
        e=pair_scores(s,y)
        hits=[]
        for perm in p:
            k=0
            for a,b in enumerate(perm):
                left,right=y[0,a],y[1,b]
                self.assertNotEqual(left,right)
                for trial,order,u,v in [(0,a,left,right),(1,b,right,left)]:
                    k+=.5+.5*np.sign(s[trial,order,u]-s[trial,order,v])
            hits.append(k)
            self.assertEqual(e[np.arange(3),perm].sum(),k)
        self.assertAlmostEqual(np.mean(hits),(w*e).sum())
        with self.assertRaises(ValueError):pairings(np.repeat(y[:1],2,axis=0))
