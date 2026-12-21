import unittest
import numpy as np
from prospective_pairs import ticks,sequential,hidden
from quota import apply
class TimedPairs(unittest.TestCase):
    def test_missed_trigger(self):
        time=np.array([0,7,14,28,35,42,49])*250
        j=ticks(time,250,7)
        np.testing.assert_array_equal(j,[0,1,2,4,5,6,7])
        rng=np.random.default_rng(145);x=rng.normal(size=(len(j),2));g=np.array([[2.,-2.],[-2.,2.]])
        q=sequential(x,g,j)
        kept=[0,1,3,4,5,6]
        np.testing.assert_allclose(q['timed'][kept][1::2],apply(x[kept],(1,1))['prefix'][1::2],atol=1.e-10)
        np.testing.assert_allclose(q['timed'][[0,2,3,5]],q['unary'][[0,2,3,5]])
        for i in range(2,len(j)):
            r=sequential(x[:i],g,ticks(time[:i],250,7))
            for key in q:np.testing.assert_allclose(r[key],q[key][:i])
    def test_ties(self):
        x=np.zeros((31,2));g=np.zeros((2,2));t=np.arange(len(x))
        v=sequential(x,g,t)
        for p in v.values():np.testing.assert_allclose(np.exp(p),.5)
