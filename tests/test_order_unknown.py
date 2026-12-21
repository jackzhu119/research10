import unittest
from itertools import permutations,product
import numpy as np
from native_signal import DEFAULT
from permutation_clock import Clocks
from packet_source import synth
from order_unknown import decode,canonical,potential,enumerate_clocks
class OrderTest(unittest.TestCase):
    def test_space(self):
        self.assertEqual([potential(k,24) for k in ['H','HH','HV']],[2048,1492992,47775744])
        self.assertIsNone(canonical([1,2,3,2],'HH'))
        np.testing.assert_array_equal(canonical([4,2,1,3,2,1,3,4],'HH'),[3,1,2,4,1,2,3,4])
    def test_short_enumeration(self):
        for typ in ('H','HH','HV'):
            for seed in [5,11,22]:
                ex=synth(seed,typ)
                w=2*len(typ);n=2*w+1
                clock=Clocks(ex.packets[:n],typ,DEFAULT)
                all_pp=list(permutations(range(1,w+1)))
                orders=np.array([a+b+(1,) for a,b in product(all_pp,repeat=2)])
                result=clock.mismatch(orders)
                for row,k in zip(orders,result):
                    if k<n:continue
                    alt=np.r_[canonical(row[:-1],typ),2]
                    self.assertEqual(clock.mismatch(alt[None,:])[0],n)
                truth={tuple(canonical(q[:-1],typ)) for q in orders[result==n]}
                for chunk in (24,32768):
                    actual={tuple(u) for _,t,ok in enumerate_clocks(clock,chunk) if t is not None for u in t[ok]}
                    self.assertEqual(truth,actual)
                    p,q,_=decode(clock,chunk)
                    self.assertEqual(len(truth),q.count)
                    self.assertLessEqual(q.count,p.count)
                    pos=q.positions()
                    for x in truth:self.assertTrue(np.all((pos==0)|(pos==x)))
