import unittest
import itertools
import numpy as np
from priority_assignment import first_pair,simulate,forecast,describe


class QueueRules(unittest.TestCase):
    def test_all_small(self):
        for n,m in itertools.product(range(2,5),repeat=2):
            for k in range(min(n,m)+1):
                A=set(range(n));B=set(range(k))|set(range(n,n+m-k))
                carried=0;count=0
                for perm in itertools.permutations(sorted(A|B)):
                    i=next(v for v in perm if v in A)
                    j=next(v for v in perm if v!=i and v in B)
                    carried+=j in A;count+=1
                p,a=first_pair(n,m,k)
                self.assertAlmostEqual(p,carried/count)
                self.assertAlmostEqual(a,.5+.5*(m*carried/count-k)/(m-1))

    def test_visibility(self):
        rng=np.random.default_rng(23)
        g=np.array([rng.permutation(28)[:14]for _ in range(55)])
        a=forecast(g,500,[7])
        b=forecast(g[:14],500,[7])
        np.testing.assert_equal(a[:14],b)
        y=simulate(g,np.ones((80,55),bool),rng,'priority')
        self.assertTrue((y[:,:,None]==g).any(2).all())
        self.assertTrue(np.all(y[:,1]!=y[:,0]))

    def test_assignment(self):
        g=np.tile(np.arange(14),(55,1))
        p=np.tile(np.arange(55)<50,(40,1))
        y=simulate(g,p,np.random.default_rng(19),'priority')
        np.testing.assert_equal(np.sort(y[:,:14]),np.tile(np.arange(14),(40,1)))
        np.testing.assert_equal(y[:,50:],-1)
        d=describe(g,y)
        np.testing.assert_equal(d[:,0],.5)
        np.testing.assert_equal(d[:,3],14)
