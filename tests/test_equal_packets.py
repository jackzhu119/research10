from itertools import product
import unittest
import numpy as np
from equal_packet_audit import queue,cases,symbolic,compare
from equal_packets import PairClock,affected
from marginal_reference import raw,Marginal

class TestEqual(unittest.TestCase):
    def test_symbols(self):self.assertTrue(symbolic())
    def test_age_band(self):
        for L in (2,4,13):
            for q in ((1,),(1,1),(2,4,3),(3,3,3,3)):
                for n in (0,1,2,4,7):
                    r,k,total=cases(q,n,L)
                    self.assertEqual(k,2**r)
        self.assertEqual(affected([5]*5,5,15),[2])
        self.assertEqual(affected([5]*5,5,16),[1,2])
        self.assertEqual(affected([2]*4,2,20),[0,1,2,3])
    def test_observer(self):
        for L in (2,8,750):compare(L,4233)
        m=PairClock(3,[[0.,1.]])
        m.consume(np.ones((5,1)))
        with self.assertRaises(ValueError):m.consume(np.ones((4,1)))
        m.consume(np.zeros((5,1)))
        np.testing.assert_array_equal(m.moments(),[[.5,.5]])
    def test_literal(self):
        rng=np.random.default_rng(126)
        for L in (4,10):
            for n in range(6):
                length=[2,3,3]
                size=[a for m in length for a in (m,m)]+([n] if n else [])
                pm=PairClock(L,[[2.,1.]])
                packets=[rng.normal(size=(q,1)) for q in size]
                for a in packets:pm.consume(a)
                x=np.concatenate(packets)[:,0]
                z=np.column_stack([x,x*x]);mom=[]
                for flip in product((0,1),repeat=len(length)):
                    y=[j for c in flip for j in (c,1-c)]+([0] if n else [])
                    num,den=queue(size,y,L)
                    mom.append(np.array(num)@z/den)
                np.testing.assert_allclose(pm.moments()[0],np.mean(mom,0),atol=1e-12)
