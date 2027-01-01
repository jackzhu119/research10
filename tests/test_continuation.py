import unittest,itertools
import numpy as np
from continuation import exposure,freeze,audit_moments,estimate,release


class Continuation(unittest.TestCase):
    def test_identical_risk_sets(self):
        r=np.random.default_rng(767)
        for n in range(2,7):
            x=r.random((n,9))
            end=r.integers(1,9,size=n)
            a=exposure(x,end)
            p=list(itertools.permutations(end))
            full=[];active=[]
            for e in p:
                paths=np.stack([z[np.minimum(k-1,np.arange(9))]for z,k in zip(x,e)])
                full.append(paths.mean(0))
                active.append([x[np.asarray(e)>k,k].mean()for k in range(max(end))])
            np.testing.assert_allclose(np.mean(full,0),a['random_frozen'])
            np.testing.assert_allclose(np.mean(active,0),a['random_active'][:max(end)])
            self.assertTrue(np.isnan(a['active'][max(end):]).all())

    def test_variance_and_whole_sample(self):
        v=np.round(np.random.default_rng(42).random((7,9)),1)
        e=np.arange(1,8);u=freeze(v,e)
        for m in range(1,len(v)+1):
            res=audit_moments(v,e,m)
            vals=[estimate(u,s,v[list(s)])for s in itertools.combinations(range(7),m)]
            for label in ['plain','adjusted']:
                a=np.stack([t[label]for t in vals])
                np.testing.assert_allclose(a.mean(0),v.mean(0),atol=1.e-13)
                np.testing.assert_allclose(a.var(0),res[label]['curve'],atol=1.e-13)
                self.assertAlmostEqual(a.mean(1).var(),res[label]['average'])

    def test_decision(self):
        a=np.array([[[0,1],[2,0],[3,0],[0,0]],[[1,1],[0,0],[0,2],[1,1]]],float)
        q,z=release(a)
        np.testing.assert_array_equal(q,[3,4]);np.testing.assert_array_equal(z,[True,False])
        x=a.copy();x[:,3]=90
        np.testing.assert_array_equal(release(x)[0],q)

    def test_bad_inputs(self):
        v=[[1,1],[0,1]]
        for k in [0,3,1.,True]:
            with self.assertRaises(ValueError):audit_moments(v,[1,2],k)
        for e in [[0,2],[1,3],[1],[1,1.]]:
            with self.assertRaises(ValueError):freeze(v,e)
        for s in [[1,1],[0,2],[-1,1],[]]:
            with self.assertRaises(ValueError):estimate(v,s,v)
        with self.assertRaises(ValueError):release(np.ones((2,2,1)))
