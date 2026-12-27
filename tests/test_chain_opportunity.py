import unittest
import numpy as np
from chain_opportunity import opportunity
from chain_score import observe


class OpportunityTests(unittest.TestCase):
    def test_regular_and_interleaved(self):
        e=np.ceil(np.arange(-4,13)*256/20).astype(int)
        a=opportunity(e,np.arange(20)*32)
        self.assertEqual(a,dict(physical_p=5,physical_q=2,opportunity=1,nominal_edges=18))
        b=opportunity(e,np.arange(20)*64)
        self.assertEqual(b,dict(physical_p=5,physical_q=1,opportunity=1,nominal_edges=19))
        t=np.arange(20)*32;t[9]+=1
        c=opportunity(e,t)
        self.assertEqual(c,dict(physical_p=0,physical_q=0,opportunity=0,nominal_edges=16))
        with self.assertRaises(ValueError):opportunity(e,np.array([0,0]))

    def test_odd_spacing(self):
        e=np.arange(13)
        t=np.r_[0,np.cumsum(np.tile([3,2],6))]
        q=opportunity(e,t)
        self.assertEqual(q['opportunity'],1)
        self.assertEqual((q['physical_p'],q['physical_q']),(5,2))

    def test_scoring(self):
        pi=np.array([2,1,3,0])
        r=dict(o_path=np.array([3,1,0,2]),o_status=np.array('ok'),
            o_edges=np.array([[3,0,5],[1,2,5]]),o_meta=np.array([5,2,2,1.]))
        d=observe(r,'o',pi)
        self.assertEqual((d['exact'],d['short_two'],d['phase_average']),(1,2,.5))
