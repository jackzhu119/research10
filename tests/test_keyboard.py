import unittest
import itertools
import numpy as np
from partition_repair import repair,latin,edits,incidence,slots,obstacles
from prefix_votes import check_grid
from vote_audit import audit


class TestRepair(unittest.TestCase):
    def test_latin(self):
        for n in range(2,9):
            a=latin(n)
            self.assertEqual(a.shape,(3*n,n*n))
            q=a.T@a
            self.assertTrue((q[np.triu_indices(n*n,k=1)]<=1).all())
            r=repair(a,True)
            np.testing.assert_array_equal(r.layout,a)
            self.assertEqual(r.objective,0)
            self.assertTrue(r.min_reduced_cost>=0)

    def test_fully_repeated(self):
        for n in range(2,8):
            k=np.repeat(np.arange(n),n)
            a=incidence(np.stack([k,k,k]),n)
            b=repair(a)
            self.assertEqual(b.changed,n*n-n)
            self.assertEqual(b.transitions,n*n-n)
            self.assertFalse(b.fixed_feasible)
            self.assertTrue(obstacles(a))
            with self.assertRaises(ValueError):repair(a,True)

    def test_all_costs_small(self):
        # Enumerate every possible final assignment for small problems.
        rng=np.random.default_rng(627)
        for n in (2,3):
            m=n*n
            states=np.array([v for v in itertools.product(range(n),repeat=m)
                             if np.all(np.bincount(v,minlength=n)==n)])
            for _ in range(24):
                x,y,z=states[rng.integers(len(states),size=3)]
                a=incidence([x,y,z],n)
                ok=np.all(np.diff(np.sort((x*n+y)*n+states,axis=1),axis=1)>0,axis=1)
                legal=states[ok]
                e=np.sum(legal!=z,1)
                delta=np.abs(legal-z).sum(1)
                old=np.bincount(y*n+z,minlength=m)
                cross=np.array([np.maximum(np.bincount(y*n+k,minlength=m)-old,0).sum() for k in legal])
                possible=list(zip(e,cross,delta))
                b=repair(a)
                self.assertEqual(edits(a,b.layout),min(possible))
                fixed=[v for v in possible if v[1]==0]
                self.assertEqual(bool(fixed),not bool(obstacles(a)))
                if fixed:self.assertEqual(edits(a,repair(a,True).layout),min(fixed))
                else:
                    with self.assertRaises(ValueError):repair(a,True)
                self.assertEqual(repair(b.layout).changed,0)

    def test_input(self):
        for bad in (np.ones(3),np.zeros((18,36)),np.zeros((17,36)),np.eye(4),[[None]]):
            with self.assertRaises(ValueError):repair(bad)
        a=latin(6)
        b=a.copy();b[0,0]=np.uint8(2)
        with self.assertRaises(ValueError):slots(b)
        with self.assertRaises(ValueError):edits(a,a[::-1])


class TestPrefixes(unittest.TestCase):
    def test_all(self):
        rng=np.random.default_rng(624)
        for n in (2,3,6):
            a=latin(n)[:2*n]
            codes=np.stack([np.hstack([rng.permutation(n*2)for j in range(5)])for i in range(3)])
            x=rng.standard_normal(codes.shape)
            x[0]=0.
            q=check_grid(x,codes,n)
            self.assertFalse(q['changed'].any())
            for h in range(len(x)):
                for k in range(5):
                    stop=(k+1)*2*n
                    rec=audit(a[codes[h,:stop]],x[h,:stop])
                    np.testing.assert_array_equal(rec.winners[0,0],q['credit'][h,k])
                    np.testing.assert_allclose(rec.flash[:,0],q['flash'][h,k],atol=1e-12)
            for bad in (np.zeros_like(codes),codes.astype(float),codes[:,:-1]):
                with self.assertRaises(ValueError):check_grid(x,bad,n)

    def test_future(self):
        x=np.random.default_rng(800).normal(size=(2,60))
        c=np.tile(np.arange(12),(2,5)).astype('u1')
        out=check_grid(x,c)
        x[:,36:]+=10000
        other=check_grid(x,c)
        for key in out:np.testing.assert_array_equal(out[key][:,:3],other[key][:,:3])


if __name__=='__main__':unittest.main()
