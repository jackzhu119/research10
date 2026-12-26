import sys
import unittest
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'src'),str(root/'audit')]
from epoch_reassembly import exact,unique_path,approximate


class TestReassembly(unittest.TestCase):
    def test_recover(self):
        rng=np.random.default_rng(79)
        ticks=np.r_[0,np.cumsum(rng.integers(47,101,39))]
        signal=rng.normal(size=ticks.max()+400)
        ix=rng.permutation(len(ticks))
        x=signal[ticks[ix,None]+np.arange(400)]
        x=(x-x[:,:100].mean(1,keepdims=True)).astype('float32')
        p,_,t=exact(x)
        np.testing.assert_array_equal(p,np.argsort(ix))
        np.testing.assert_array_equal(t,ticks)
        self.assertIsNone(exact(x[:,:30])[0])
        self.assertIsNone(exact(x[[0,0,1]])[0])
        self.assertIsNone(exact(np.zeros_like(x))[0])

    def test_unique(self):
        a=np.array([[0,1,2],[0,0,1],[0,0,0]])
        self.assertTrue(np.array_equal(unique_path(a)[0],[0,1,2]))
        a[0,1]=0
        self.assertIsNone(unique_path(a)[0])
        a[0,1]=1
        a[2,0]=1
        self.assertIsNone(unique_path(a)[0])

    def test_assignment(self):
        rng=np.random.default_rng(290)
        x=rng.normal(size=(200,16))
        ix=rng.permutation(40)
        z=x[ix[:,None]*3+np.arange(16)]
        f,p=approximate(z,range(1,5))
        self.assertEqual(f,np.argmin(ix))
        self.assertTrue(np.array_equal(p,np.argsort(ix)))
