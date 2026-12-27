import unittest
import numpy as np
from reciprocal_mass import plan,evaluate,interval_capacity


class ReciprocalTests(unittest.TestCase):
    def test_four(self):
        # Every loop-free directed graph through four states. An independent
        # cut calculation considers all subsets including the empty set.
        n=4;states=np.arange(n)
        sets=(np.arange(1<<n)[:,None]&(1<<states))>0
        i,j=np.nonzero(~np.eye(n,dtype=bool))
        for k in range(1<<len(i)):
            a=np.zeros((n,n),bool);a[i,j]=(k&(1<<np.arange(len(i))))>0
            m,w=plan(states,a)
            upper=n-(sets.sum(1)-(sets@(a&a.T)).sum(1)).max()
            self.assertEqual(w['retained'],upper)
            self.assertEqual(m.sum(),upper)
            self.assertEqual(n-upper,w['left']-w['neighbors'])
            if upper:
                self.assertEqual(evaluate(states,np.tile([1,0,0,-1],(n,1)),m),.5)

    def test_order_and_radius(self):
        rng=np.random.default_rng(547)
        for _ in range(90):
            p=rng.integers(0,9,size=22);r=int(rng.integers(0,9))
            a=np.abs(p[:,None]-np.arange(9))>r
            m,w=plan(p,a)
            self.assertEqual(interval_capacity(np.bincount(p,minlength=9),r)[0],w['retained'])
            order=rng.permutation(len(a));v,_=plan(p[order],a[order])
            np.testing.assert_array_equal(m[order],v)
            self.assertTrue(np.allclose(m.sum(1)<=1+1.e-12,True))

    def test_odd_clique(self):
        t=np.arange(3);a=~np.eye(3,dtype=bool)
        m,w=plan(t,a)
        self.assertEqual(w['retained'],3)
        np.testing.assert_array_equal(m,a*.5)
        self.assertEqual(evaluate(t,np.eye(3),m),1.)

    def test_unsupported(self):
        a=np.tile([False,True],(7,1));t=np.zeros(7,int)
        m,w=plan(t,a)
        self.assertEqual(w['retained'],0)
        self.assertTrue(np.isnan(evaluate(t,np.ones(a.shape),m)))
        with self.assertRaises(ValueError):plan(t,~a)
        with self.assertRaises(ValueError):plan(t+2,a)
        with self.assertRaises(ValueError):plan(t,a.astype(float))
        with self.assertRaises(ValueError):interval_capacity(np.array([1,0,-1]),1)
        self.assertEqual(plan(t[:0],a[:0])[1]['total'],0)
