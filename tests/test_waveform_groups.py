import unittest
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from waveform_groups import propose,affinities,tree,cut,plan


class WaveGroups(unittest.TestCase):
    def test_equal(self):
        rng=np.random.default_rng(742)
        x=rng.normal(size=(12,3,13))
        for shift in (True,False):
            a=affinities(x,shift)
            g=list(range(1,7))if shift else [0]
            for i,j in [(0,2),(1,6),(5,10)]:
                vals=[]
                for k,l in [(i,j),(j,i)]:
                    for t in g:
                        p=x[k,:,t:];q=x[l,:,:13-t]
                        u=[(y-y.mean(1,keepdims=True)).ravel()for y in (p,q)]
                        vals.append(np.corrcoef(*u)[0,1])
                self.assertAlmostEqual(max(vals),a[i,j])
            edges,w=tree(a)
            v=2-a;np.fill_diagonal(v,0.)
            r=minimum_spanning_tree(v)
            np.testing.assert_allclose(np.sort(2-r.data)[::-1],w,rtol=0,atol=1e-12)
            self.assertEqual(len(set(cut(edges,6))),6)

    def test_recover(self):
        rng=np.random.default_rng(272)
        n=6;t=10
        streams=rng.normal(size=(n,4,400))
        idx=rng.permutation(n*t)
        x=np.array([a[:,j:j+40]for a in streams for j in range(0,t*8,8)])[idx]
        x=x*rng.uniform(.1,3,size=(n*t,1,1))+rng.normal(size=(n*t,4,1))
        out=propose(x,n)
        group=out['group']
        np.testing.assert_array_equal(np.equal.outer(group,group),np.equal.outer(idx//t,idx//t))
        self.assertEqual(len(set(out['fold'])),5)
        self.assertGreater(out['weight'][n*t-n-1],out['weight'][n*t-n])

    def test_uninformative(self):
        # The number K alone cannot validate a result.
        x=np.zeros((18,2,15))
        z=propose(x,5)
        self.assertTrue(np.all(z['weight']==-1))
        self.assertEqual(len(set(z['group'])),5)

    def test_invalid(self):
        for v in (np.zeros((5,8)),np.zeros((5,1,5)),np.full((5,2,10),np.nan)):
            with self.assertRaises(ValueError):propose(v,5)
        with self.assertRaises(ValueError):propose(np.zeros((5,2,10)),6)
        with self.assertRaises(ValueError):plan([0,1,2],4)
        with self.assertRaises(ValueError):cut([(0,0),(1,2)],2)
        with self.assertRaises(ValueError):tree(np.eye(5))
