"""Exact finite-window reconstruction, position renaming, independent signals."""
import unittest,numpy as np
from clock_identity import implied
from epoch_reassembly import overlaps,unique_path
from marker_views import path_audit
from command_traces import node

class Graph(unittest.TestCase):
    def test_physical(self):
        rng=np.random.default_rng(471)
        for n in [103,400,409]:
            for k in range(8):
                g=rng.integers(n//8,n//3 if k==0 else n,11)
                g[1]=n//2
                if k>0:g[2]=n//2+1
                t=np.r_[0,np.cumsum(g)]
                d,z,x,count=implied(t[None,:],n)
                y=rng.normal(size=t[-1]+n)[t[:,None]+np.arange(n)]
                y=(y-y[:,:25].mean(1,keepdims=True)).astype('float32')
                real,r=path_audit(y,t,rng)
                np.testing.assert_array_equal(real.astype('float32'),d[0])
                self.assertEqual(bool(r[0]),bool(x[0].all()))
                self.assertTrue(x[0,1])
                if k>0:self.assertFalse(x[0,2])
                order=rng.permutation(12)
                A=overlaps(y[order])
                np.testing.assert_array_equal(node(A),z[0,order])
                self.assertEqual((A>0).sum(),count[0])
                F,N,C,_=implied(t[None,order],n)
                np.testing.assert_array_equal(F[0],d[0,order])
                np.testing.assert_array_equal(N[0],z[0,order])
                np.testing.assert_array_equal(C,x)
    def test_no_implicit_order(self):
        with self.assertRaises(ValueError):implied(np.array([[4,4,7]]),103)
        with self.assertRaises(ValueError):implied(np.array([[1.1,2.1,2.2]]),103)
        f,n,c,d=implied(np.array([[32,7,123,410]]),103)
        self.assertEqual(d[0],1);self.assertFalse(c.all())
        np.testing.assert_array_equal(n[0,:,1],[0,25,0,0])

if __name__=='__main__':unittest.main()
