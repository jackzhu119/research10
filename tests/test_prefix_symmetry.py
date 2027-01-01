import numpy as np
import unittest
from itertools import combinations,permutations,product
from prefix_symmetry import group,labels,flow
from evidence_rotation import split_max


class DisplayAudit(unittest.TestCase):
    def test_exact(self):
        a=np.array([[1,1,0,0,0,1],[0,0,1,1,1,1]])
        p=np.array([.05,.2,.3,.1,.2,.15])
        u=group(a,p)
        rotations=list(product(permutations((0,1)),permutations((2,3,4))))
        ref=np.mean([p[list(i+j+(5,))]for i,j in rotations],0)
        np.testing.assert_allclose(ref,u['projected'])
        self.assertAlmostEqual(u['tv'],max(abs((p-ref)[list(ix)].sum())for m in range(7)
                                          for ix in combinations(range(6),m)))
        self.assertAlmostEqual(u['max_single'],max(abs(p-ref)))
        np.testing.assert_allclose(u['projected'],group(a,u['projected'])['projected'])
        self.assertAlmostEqual(u['uniform_code'],.5)
        self.assertEqual(u['classes'],3)
        self.assertEqual(labels(np.empty((0,6))).tolist(),[0]*6)

    def test_prefix(self):
        r=np.random.default_rng(787)
        x=r.integers(0,2,size=(111,48));x[:,5]=x[:,4]
        x[84,5]=1-x[84,4]
        self.assertEqual(labels(x[:84])[4],labels(x[:84])[5])
        self.assertNotEqual(labels(x)[4],labels(x)[5])
        y=split_max(r.normal(size=(3,4))@x[:4])
        q=group(x[:7],y)
        np.testing.assert_allclose(q['tv'],0,atol=1.e-13)
        n=np.eye(48)[[1,3,9]]
        z=flow(x[:4],y,n)
        np.testing.assert_allclose(z['delta'],z['within']+z['between'])
        for h in np.unique(q['index']):
            idx=q['index']==h
            np.testing.assert_allclose(q['residual'][:,idx].sum(1),0,atol=1.e-13)

    def test_error(self):
        for a in ([[1,2]],[[False]],[[np.nan,0]],[[1,'0']]):
            with self.assertRaises(ValueError):labels(a)
        for a in ([1],[1,1],[1.2,-.2],['0','1']):
            with self.assertRaises(ValueError):group([[0,1]],a)
        with self.assertRaises(ValueError):flow([[1,1]],[1,0],[[1,0]])
