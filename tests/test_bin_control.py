import unittest
import numpy as np
from bin_control import fixed_map,project,sensor,physical,censored,graph,simulation


class TestControl(unittest.TestCase):
    def test_orthogonal(self):
        rng=np.random.default_rng(10)
        for fs in (128,512):
            x,q,p,b=fixed_map(fs)
            raw=rng.integers(-20,21,(18,q[-1]))
            np.testing.assert_array_equal(raw,raw[:,p][:,b])
            for j,k in zip(q,q[1:]):
                v=raw[:,j:k];u=raw[:,p[j:k]]
                np.testing.assert_array_equal(v@v.T,u@u.T)
                np.testing.assert_array_equal(v.sum(1),u.sum(1))
            E=raw.reshape(6,3,-1).transpose(0,2,1)
            a,A=project(E,q,True)
            d,D=project(E[:,p],q,True)
            np.testing.assert_array_equal(a,d)
            np.testing.assert_array_equal(A,D)

    def test_shuffled_real_and_control(self):
        rng=np.random.default_rng(1)
        for fs in (128,512):
            L=fixed_map(fs)[1][-1]
            t=np.arange(12)*round(fs/5)+fs
            p=rng.permutation(12)
            x=rng.normal(size=(fs*5,8))
            f,w,d,b,r=sensor(x,t,fs,3,p)
            np.testing.assert_array_equal(d,physical(t,fs))
            self.assertFalse(b.any())
            self.assertLess(r,1.e-12)
            self.assertEqual(w.shape,(12,L))
            g,h=simulation(t,fs,p,rng)
            np.testing.assert_array_equal(g,d)
            np.testing.assert_array_equal(h,b)
            f1,w1,d1,b1,r1=sensor(x,t[p],fs,3,np.arange(12))
            np.testing.assert_array_equal(d1,d[p][:,p])
            np.testing.assert_array_equal(f1,f[p])
            np.testing.assert_array_equal(w1,w[p])

    def test_censoring(self):
        t=np.array([0,10,24,80])
        d=physical(t,128)
        a,b=censored(d,103)
        np.testing.assert_array_equal(a,[10,14,52,52])
        np.testing.assert_array_equal(b,[52,10,14,52])
        G=graph(d,103)
        self.assertEqual(G[0,1],2)
        self.assertEqual(G[2,0],2)
        self.assertEqual(G[3].sum(),0)

    def test_reject(self):
        with self.assertRaises(ValueError):fixed_map(1)
        with self.assertRaises(ValueError):sensor(np.ones((20,2)),np.arange(3),128,1,np.arange(3))
        with self.assertRaises(ValueError):censored(np.full((3,3),80),120)
        with self.assertRaises(ValueError):censored(np.ones((3,4)),100)
