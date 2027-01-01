import unittest
import numpy as np
from stop_clock import clocks


class ClockTest(unittest.TestCase):
    def test_latency(self):
        d=np.eye(14,dtype=int)
        k,z,p=clocks(d,np.arange(14)*32,14*32,256)
        self.assertEqual(k,7)
        self.assertEqual(z[0].argmax(),7)
        self.assertEqual(z[2].argmax(),13)
        np.testing.assert_allclose(p.sum(1),1)
        np.testing.assert_allclose(p[1],p[4])

    def test_delay(self):
        m=[[1,1,1],[1,0,0],[0,1,0]]
        for end,k in [(799,-1),(800,0),(1049,0),(1050,1),(1100,2)]:
            h,z,p=clocks(m,[0,250,300],end,1000)
            self.assertEqual(h,k)
            np.testing.assert_allclose(z[1],[2/3,2/3,1/3])
            np.testing.assert_allclose(p[1],[4/9,4/9,1/9])
            np.testing.assert_allclose(p.sum(1),1)

    def test_invalid(self):
        cases=[([],[],0),([[1,0],[0,1]],[1,0],2),([[1,1]],[0],0),([[1,2]],[0],1),
                ([[0,0]],[0],1),([[1,0]],[-1],5)]
        for d,t,b in cases:
            with self.assertRaises(ValueError):clocks(d,t,b,256)
