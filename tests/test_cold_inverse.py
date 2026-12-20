import unittest
import numpy as np
from cold_inverse import K,candidates,separate,select
from rekernel import independent

class Tests(unittest.TestCase):
    def test_interval(self):
        rng=np.random.default_rng(96)
        q=rng.uniform(0,4095,(500,2))
        u,v=q.T
        exact=np.column_stack([(4095-u-v)/2.,(u-v)/2.])
        self.assertLess(abs(separate(np.floor(q))-exact).max(),.5)
    def test_identification(self):
        rng=np.random.default_rng(196)
        names='C3 C1 C5 FC3 CP3 C4 C2 C6 FC4 CP4 F4'.split()
        u,v=candidates(names,'C3');q,w=candidates(names,'C4')
        self.assertEqual(len(q),1+4*(1+len(names)-5))
        W=np.stack([u[v.index('C1->omit')],q[w.index('FC4->F4')]])
        wave=rng.normal(size=(len(names),120+40*90))
        src=W@wave
        z=np.array([[np.sqrt(independent(x[i:i+160],1)) for i in range(0,40*90,40)] for x in src])
        l,r=K*np.cumsum(z,axis=1)
        positions=np.floor(2047.5+np.column_stack([r-l,-r-l]))
        test,info=select(wave,positions,names)
        np.testing.assert_array_equal(test[0],W)
        positions[-1]=0;wave[:,-40:]=1.e3
        order=rng.permutation(len(names))
        check,_=select(wave[order],positions,np.array(names)[order])
        np.testing.assert_array_equal(check[0][:,np.argsort(order)],W)
