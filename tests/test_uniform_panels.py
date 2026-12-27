import unittest
from itertools import combinations, product, permutations
import numpy as np
from uniform_panels import check, decompose, place, slots, prospective, draw


class Assignments(unittest.TestCase):
    def test_exhaustive(self):
        # Enumerate *all* sets of m pointwise-disjoint assignments. Compare
        # feasibility for every common integer interval to the degree test.
        for k,m,n in [(3,2,3),(4,3,3),(3,2,1)]:
            for x in product(list(combinations(range(k),m)),repeat=n):
                p=np.array(x)
                degree=np.bincount(p.ravel(),minlength=k)
                bounds=set()
                for table in product(*[list(permutations(row))for row in x]):
                    loads=np.array([[c.count(a)for a in range(k)]for c in zip(*table)])
                    bounds.add((loads.min(),loads.max()))
                for s in range(n+1):
                    for t in range(s,n+1):
                        self.assertEqual(any(a>=s and b<=t for a,b in bounds),
                                         s*m<=degree.min()and degree.max()<=t*m)

    def test_many(self):
        rng=np.random.default_rng(519)
        for _ in range(512):
            k=rng.integers(2,38);m=rng.integers(2,k+1);n=rng.integers(1,60)
            p=np.array([rng.permutation(k)[:m]for i in range(n)])
            z=decompose(p,k,rng)
            r=place(z,rng)
            np.testing.assert_array_equal(np.sort(p),np.sort(r))
            for tt in z.T:
                for j in range(k):
                    self.assertLess(abs((tt==j).sum()*m-(p==j).sum()),m)
                u=(r==tt[:,None])
                self.assertTrue(np.all(u.sum(1)==1))
                self.assertLess(int(np.ptp(u.sum(0))),2)
            self.assertTrue(np.all(slots(r,z).sum(1)==n))
            a,b,c=prospective(k,m,n,0 if k==m else 3,rng)
            d,f=check(a[b],c[b],k)
            self.assertLess(int(np.ptp(d)),2)
            self.assertLess(int(np.ptp(f)),2)
            y=draw(a,b,c,k,rng)
            np.testing.assert_array_equal((a==y[:,None]).sum(1),b)
            self.assertTrue(np.any(np.all(c[b]==y[b,None],axis=0)))

    def test_invalid(self):
        rng=np.random.default_rng(29)
        for p in [[[1,1]],[[1,2]],[[0,-1]],[[0]],[[1.,0.]]]:
            self.assertRaises(ValueError,decompose,p,2,rng)
        self.assertRaises(ValueError,prospective,2,2,8,1,rng)
        self.assertRaises(ValueError,check,[[0,1],[0,1]],[[0,1],[0,1]],2)
        self.assertRaises(ValueError,slots,[[0,1]],[[1,2]])
