import numpy as np
import unittest
from clock_exit import Epochs,profile,minimum,models,displacements,pairs

class TestStoppedClock(unittest.TestCase):
    def synthetic(self,L,init,route,missing=3):
        rng=np.random.default_rng(2131)
        run=np.repeat([1,2,3],40)
        n=rng.integers(14,56,size=len(run))
        y=np.concatenate([rng.permutation(np.tile(np.arange(1,5),10)) for i in range(3)])
        x=[rng.normal(size=(i-missing,2)) for i in n]
        a=Epochs(run,y,n,x,missing)
        # Plant a constant standardized terminal radius chronologically.
        for r in [2,3]:
            for i in np.flatnonzero(run==r):
                ix,q=models(a,{'real':(init,route,L)},r)
                mu,m2=q['real'][np.flatnonzero(ix==i)[0]].T
                st=np.sqrt(m2-mu**2)
                d=rng.uniform(-4.,4.,size=2)
                d[rng.integers(2)]=rng.choice([-8.,8.])
                x[i]+=mu-x[i].mean(0)+st*d/len(x[i])
        return a
    def test_recover(self):
        for init,path,L in [('carry','HH',119),('fresh','VH',86)]:
            a=self.synthetic(L,init,path)
            ages=np.arange(55,151)
            z=profile(a.prior(),ages)
            law,ties=minimum(z,ages)
            self.assertEqual(law,(init,path,L));self.assertEqual(ties,1)
            self.assertLess(z.min(),1e-12)
            ix,q=models(a,{'f':law})
            np.testing.assert_allclose(abs(displacements(a,ix,q['f'])).max(1),8.)
    def test_no_outcomes_or_future(self):
        a=self.synthetic(120,'carry','HV',0)
        ages=np.arange(100,130);c=profile(a.prior(),ages)
        laws={'law':minimum(c,ages)[0]}
        i,q=models(a,laws)
        a.actual=np.zeros_like(a.n);a.points=None
        a.x[-1]*=20;a.command[-1]=3
        j,z=models(a,laws)
        np.testing.assert_array_equal(q['law'],z['law'])
        np.testing.assert_array_equal(c,profile(a.prior(),ages))
        with self.assertRaises(ValueError):profile(a,ages)
    def test_nine_second_cap(self):
        r=np.repeat([1,2,3],8)
        y=np.tile([1,2],12);n=np.tile([151,226,153,188],6)
        rng=np.random.default_rng(218)
        q=Epochs(r,y,n,[rng.normal(size=(i,1)) for i in n],0,1,226)
        self.assertEqual(q.prior().cap,226)
        z=profile(q.prior(),np.arange(10,12))
        self.assertEqual(z.shape,(2,1,2))
        self.assertTrue(np.isfinite(z).all())
    def test_pairs(self):
        self.assertAlmostEqual(pairs(np.array([[0.],[2.],[0.],[4.]]))[0],(4+1/3)/6)
