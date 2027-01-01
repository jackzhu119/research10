import unittest
import numpy as np
from evidence_rotation import split_max,path_and_rotation


class ExposureTest(unittest.TestCase):
    def test_direct(self):
        rng=np.random.default_rng(756)
        for n in (1,2,7,20):
            s=rng.integers(0,5,n)/2
            m=rng.integers(2,size=(n,25))
            m[:,0]=1
            q=rng.integers(3,size=25)
            a,b=path_and_rotation(s,m,q)
            for j,r in enumerate((0*q,q)):
                for k in range(n):
                    np.testing.assert_array_equal(a[j,k],split_max(s[:k+1]@m[:k+1]+r))
                indicators=[]
                for t in range(n):
                    scores=np.roll(s,t)@m+r
                    hits=scores==scores.max()
                    indicators.append(hits/hits.sum())
                np.testing.assert_allclose(np.mean(indicators,0),b[j])

    def test_bad(self):
        for s,m,q in [([],[],[]),([1],[[0,0]],[.5,.5]),([1],[[1,0]],0),
                ([1],[[1,0]],[0,0,1]),([np.inf],[[1,0]],[1,2])]:
            with self.assertRaises(ValueError):path_and_rotation(s,m,q)
