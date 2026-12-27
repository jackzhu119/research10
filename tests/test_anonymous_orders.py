import unittest
import numpy as np
from anonymous_readout import apply,assessment,priors
from anonymous_orders import time_call,within,box_call,view


class Anonymous(unittest.TestCase):
    def test_true_order_scored_after_shuffle(self):
        P=np.array([3,4,2,0,1])
        y=np.array([0,1,0,1,0],bool)
        M=assessment(P.argsort(),P,np.r_[0,y],np.full(6,.4),y,-y.astype(float))
        self.assertEqual((M['aligned'],M['anonymous'],M['erp'],M['joint']),(1,.5,0,1))
        M=assessment(np.full(5,-1),P,np.r_[0,y],np.full(6,.4),y,-y.astype(float))
        self.assertEqual((M['aligned'],M['anonymous'],M['erp'],M['joint']),(.5,.5,0,0))
        with self.assertRaises(ValueError):apply(np.array([2,1,1]),y,0)

    def test_disjoint_training(self):
        a=np.tile([0,1],(3,1))
        s={(1,2):(None,a),(2,2):(None,1-a),(3,1):(None,1-a)}
        np.testing.assert_equal(priors(s,2,2,'binary')[0],a)
        np.testing.assert_equal(priors(s,1,2,'binary')[0],1-a)

    def test_native_shifts(self):
        rng=np.random.default_rng(497)
        X=rng.normal(size=(2600,5))
        t=np.arange(130,2111,128)
        u=rng.permutation(len(t))
        Z,Q=view(X,t,500,3)
        route,lag=time_call(Z[u])
        np.testing.assert_equal(u[route],np.arange(len(u)))
        np.testing.assert_equal(lag,t-t[0])
        g=np.arange(-4,13)*25
        Z2=within(Z,g,500)
        np.testing.assert_array_equal(time_call(Z2[u])[0],-1)

if __name__=='__main__':unittest.main()
