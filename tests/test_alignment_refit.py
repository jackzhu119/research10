import numpy as np
import unittest
from alignment_refit import roll_index,lookup,encode,pool
from terminal_observers import density
from common_commands import aggregate

class CyclicAlignment(unittest.TestCase):
    def test_roll(self):
        x=roll_index([2,0,1],3)
        np.testing.assert_array_equal(x,[2,0,1,3,4,5,7,8,6])
        with self.assertRaises(ValueError):roll_index([1,3],3)
    def test_held(self):
        rng=np.random.default_rng(474)
        h=np.arange(15)%5
        t=rng.integers(0,10,(len(h),36))
        t[h==3,:6]=101
        w=rng.random(t.shape)>.35
        y=rng.random(t.shape)>.8
        s=lookup(encode(t,w),y,h)
        for k in range(5):
            for j in range(5):
                tr=(h!=j)&(h!=k);te=h==j
                truth=np.zeros((te.sum(),36))
                truth[w[te]]=density(t[tr][w[tr]],y[tr][w[tr]],t[te][w[te]])
                np.testing.assert_allclose(s[k,te],truth,atol=1.e-12)
            yp=y.copy();yp[h==k]=~yp[h==k]
            np.testing.assert_array_equal(s[k],lookup(encode(t,w),yp,h)[k])
    def test_pool(self):
        rng=np.random.default_rng(475)
        c=rng.random((20,5,12)).argsort(2).reshape(20,60)
        f=rng.normal(size=(5,20,60))
        mask=(c[:,:,None]==np.arange(36)//6)|(c[:,:,None]==6+np.arange(36)%6)
        q=pool(f,c.argsort(1))
        for k in range(5):np.testing.assert_allclose(aggregate(mask,f[k]),q[k],atol=1.e-12)
if __name__=='__main__':unittest.main()
