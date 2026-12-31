import unittest
from fractions import Fraction as F
from failure_tradeoff import envelope,interval,mean_pair


class Failure(unittest.TestCase):
    def test_dominance(self):
        v=envelope(dict(a=(1,F(1,2)),b=(1,0),c=(F(1,2),F(1,2)),d=(0,0),e=(1,F(1,2))))
        self.assertEqual(v,dict(a=(0,1),b=(0,0),c=(1,1),d=None,e=(0,1)))
        self.assertEqual(interval((1,0),[(0,F(1,4))]),(0,F(4,5)))

    def test_point_and_interval(self):
        u=dict(a=(0,1),b=(1,0),c=(F(1,2),F(1,2)))
        self.assertEqual(envelope(u)['c'],(F(1,2),F(1,2)))
        u['d']=(F(2,3),F(2,3))
        self.assertEqual(envelope(u)['d'],(F(1,3),F(2,3)))
        self.assertIsNone(envelope(u)['c'])

    def test_mean(self):
        self.assertEqual(mean_pair([[1/3,0],[2/7,1/5]]),(F(13,42),F(1,10)))
        for v in ([],[[0]],[[2,1]],[[float('nan'),0]]):
            with self.assertRaises(ValueError):mean_pair(v)

    def test_reject(self):
        for v in ({},{'a':(2,1)},{'a':(1,1),'b':(-1,1)}):
            with self.assertRaises(ValueError):envelope(v)
