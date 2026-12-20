import unittest
import numpy as np
from clock_exit import Epochs
from startup_moments import Buffer
from occupancy import rolling

class Tests(unittest.TestCase):
    def test_against_scalar(self):
        rng=np.random.default_rng(82)
        for dim,route in [(1,'H'),(2,'HH'),(2,'HV')]:
            for fill in ['carry','fresh']:
                for miss in [0,3]:
                    n=rng.integers(1,25,75);cmd=rng.integers(1,2*dim+1,75)
                    x=[rng.normal(-8,9,size=(max(l-miss,0),dim)) for l in n]
                    a=Epochs(np.repeat([1,2,3],25),cmd,n,x,miss,dim)
                    u,sz=rolling(a,(fill,route,46))
                    for j,k in enumerate(route):
                        for i in range(len(n)):
                            if not i or (fill=='fresh' and i%25==0):b=Buffer(46)
                            np.testing.assert_array_equal(b.size(),sz[i,j])
                            np.testing.assert_allclose(b.mean(),u[i,j],equal_nan=True,atol=1e-9)
                            t=np.r_[np.full(min(miss,n[i]),np.nan),x[i][:,j]]
                            if (k=='H')==(cmd[i]<=2):b.update(2-int(cmd[i]%2),t)
                            else:b.pool.extend(t)
    def test_prefix(self):
        r=np.random.default_rng(280)
        n=np.full(24,40)
        xs=[r.normal(size=(l,2)) for l in n]
        a=Epochs(np.repeat([1,2,3],8),np.tile([1,2,3,4],6),n,xs,0,2)
        y=rolling(a,('carry','HV',120))[0]
        a.x[4]*=10
        z=rolling(a,('carry','HV',120))[0]
        np.testing.assert_allclose(y[:5],z[:5],equal_nan=True)
        self.assertFalse(np.allclose(y[5],z[5]))
