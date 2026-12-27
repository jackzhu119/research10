import unittest
from itertools import permutations
import numpy as np
from p3_online import design_vote,optimum,firsttwo,calls


class TestOnline(unittest.TestCase):
    def test_paths(self):
        rng=np.random.default_rng(13)
        for i in range(1,6):
            words=np.asarray(list(permutations(range(5),i)))
            for _ in range(8):
                mask=rng.random((i,5))<.45
                mask[np.arange(i),rng.permutation(5)[:i]]=True
                w=words[mask[np.arange(i),words].all(1)]
                p,n=design_vote(mask)
                self.assertEqual(n,len(w))
                np.testing.assert_allclose(p,np.eye(5)[w].mean(0))
                a=rng.integers(0,4,(i,5))
                s=a[np.arange(i),w].sum(1)
                np.testing.assert_allclose(optimum(a,mask),np.eye(5)[w[s==s.max()]].mean(0))

    def test_prefix_is_locked(self):
        rng=np.random.default_rng(479)
        a=rng.normal(size=(5,5))
        counts=np.full((5,5),8)
        c=a.copy();c[2:]=100*rng.normal(size=(3,5))
        k=counts.copy();k[2:,0]=7;k[2:,1]=9
        for mode in ('prefix','block'):
            p=calls(a,a,counts,mode);q=calls(c,c,k,mode)
            for h in p:np.testing.assert_array_equal(p[h][:2],q[h][:2])
        self.assertTrue(any(np.any(p[h][2:]!=q[h][2:])for h in p))

    def test_incoherent_graph(self):
        with self.assertRaises(ValueError):design_vote(np.array([[True,False],[True,False]]))
        with self.assertRaises(ValueError):design_vote(np.ones((3,2),bool))
        with self.assertRaises(ValueError):optimum(np.eye(3)*np.nan,np.eye(3,dtype=bool))

    def test_observations(self):
        a=np.arange(40).reshape(-1,1)
        q=np.tile(np.arange(5),8)
        z=firsttwo(a,q,np.ones(1))
        np.testing.assert_array_equal(z,np.arange(5)+2.5)
        a[10:]=10000
        np.testing.assert_array_equal(z,firsttwo(a,q,np.ones(1)))
