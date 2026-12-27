import unittest
from itertools import product,combinations
import numpy as np
from physical_support import probability,shape_probability,moves


class MatchedGeometry(unittest.TestCase):
    def test_small_populations(self):
        rng=np.random.default_rng(509)
        for n in range(2,12):
            for _ in range(35):
                s=rng.integers(-1,2,n)
                t=rng.integers(n)
                scores=rng.integers(4,size=n)
                allowed=rng.random(n)>.5
                self.assertEqual(probability(scores,t,allowed&(np.arange(n)!=t),s),0.)
                allowed[t]=True
                options=[]
                for j in np.unique(s):
                    u=(np.arange(n)!=t)&(s==j)
                    options.append(list(combinations(np.flatnonzero(u),(u&allowed).sum())))
                credit=[]
                for a in product(*options):
                    x=scores[list(sum(a,()))+[t]]
                    credit.append((x.max()==scores[t])/(x==scores[t]).sum())
                self.assertAlmostEqual(probability(scores,t,allowed,s),np.mean(credit),places=12)

    def test_stabilizer(self):
        z=moves(13)
        self.assertEqual(len(np.unique(z,axis=0)),14400)
        self.assertTrue((z[:,13]==13).all())
        self.assertTrue((z[:,12]//6==2).all())
        self.assertTrue((z[:,1]%6==1).all())
        k=np.zeros(36,dtype=bool);k[[13,14]]=True
        self.assertAlmostEqual(shape_probability(np.arange(36),13,k),1/5)
        self.assertAlmostEqual(shape_probability(np.ones(36),13,k),.5)
