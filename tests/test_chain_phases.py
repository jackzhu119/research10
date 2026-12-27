import unittest
import numpy as np
from scipy.optimize import linprog
from chain_phases import bounds,feasible,matches,solve,chains,interleave,align


def generated(n,p,q,rng):
    x=rng.normal(size=(n*p+16*q,12))
    z=x[p*np.arange(n)[:,None]+np.arange(16*q)].reshape(n,16,q,12).mean(2)
    a=rng.normal(size=(n,1,12));b=rng.uniform(.5,1.5,(n,1,1))
    return ((z+a)*b).astype('float32')


class PhaseTests(unittest.TestCase):
    def test_elimination_vs_lp(self):
        rng=np.random.default_rng(511)
        for i in range(75):
            a=rng.normal(size=(7,3))
            b=a*rng.uniform(.1,1.7)+rng.normal(size=(1,3))
            if i%2:b[3,1]+=2.
            x,y=bounds(a)
            u,v=bounds(b)
            # Independent LP keeps the three offsets explicitly.
            S=np.tile(np.eye(3),(len(a),1))
            result=linprog([0]*4,A_ub=np.vstack([np.c_[x.ravel(),S],np.c_[-y.ravel(),-S]]),
                b_ub=np.r_[v.ravel(),-u.ravel()],bounds=[(0,None)]+[(None,None)]*3,method='highs')
            self.assertEqual(feasible(x,y,u,v),i%2==0)
            self.assertEqual(result.success,i%2==0)
        self.assertFalse(feasible(*bounds(np.ones((4,1))),*bounds(np.ones((4,1)))))

    def test_screen_safety(self):
        r=np.random.default_rng(405)
        x=generated(10,5,2,r)
        lo,hi=bounds(x)
        ref=[]
        for lag in range(1,9):
            for i in range(len(x)):
                for j in range(len(x)):
                    if i!=j and feasible(lo[i,lag:],hi[i,lag:],lo[j,:-lag],hi[j,:-lag]):ref.append((i,j,lag))
        np.testing.assert_equal(matches(x),np.asarray(ref))

    def test_chains_and_reversal(self):
        rng=np.random.default_rng(91)
        for p,q,n,h in [(2,1,18,1),(5,2,28,2),(5,2,29,1),(7,3,30,6),(7,3,31,2)]:
            x=generated(n,p,q,rng)
            ix=rng.permutation(len(x))
            a=solve(x[ix])
            self.assertEqual((a.status,a.p,a.q,a.possibilities),('ok',p,q,h))
            np.testing.assert_equal(ix[a.path],np.arange(n))
            b=solve(x[ix,::-1])
            np.testing.assert_equal(ix[b.path],np.arange(n)[::-1])
            np.testing.assert_equal(np.abs(ix[a.edges[:,0]]-ix[a.edges[:,1]])*p,a.edges[:,2]*q)

    def test_structure(self):
        for a,status in [([(0,1,1),(0,2,1)],'branch'),([(0,1,2),(1,0,2)],'cycle'),
                   ([(0,1,3),(1,2,3)],'unbalanced'),([(0,1,1),(2,3,1)],'sub_bin'),
                   ([(0,1,3),(2,3,3),(0,3,6)],'conflict')]:
            self.assertEqual(chains(4,np.array(a))[0],status)
        self.assertEqual(solve(np.zeros((5,6,2),dtype='float32')).status,'no_edges')
        with self.assertRaises(ValueError):solve(np.zeros((5,6,2)))
        a=np.arange(4)
        np.testing.assert_equal(interleave([a[:2],a[2:]],[0,1]),[0,2,1,3])
        self.assertIsNone(align(np.zeros((4,12,3)),4,[a[:2],a[2:]])[1])
