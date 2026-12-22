from fractions import Fraction as F
import numpy as np,unittest
from clock_inverse import ClockIndex,interval,votes,ticks
class Inverse(unittest.TestCase):
    def test_integer(self):
        self.assertEqual(ticks('10000.000000001'),10**13+1)
        with self.assertRaises(ValueError):ticks('0.0000000001')
        self.assertEqual(interval([1,2,3],[2,3,6]),(F(2),F(2)))
        self.assertIsNone(interval([1,2,3],[2,3,7]))
        self.assertIsNotNone(interval([10**22+i*10**18 for i in range(7)],np.arange(7)*316))
    def test_index(self):
        rng=np.random.default_rng(253)
        w=np.cumsum(rng.integers(1,8,size=(215,6)),1)
        a=ClockIndex(w)
        for v in rng.integers(0,10,(100,6)).cumsum(1):
            idx,n=a.query(v)
            check=[i for i,z in enumerate(w)if interval(z,v)]
            self.assertEqual(sorted(idx),check)
            self.assertGreaterEqual(n,len(idx))
    def test_collisions(self):
        v,n,k=votes(6,[([0,1],[[2,5]]),([1,2],[[5,3]]),([2,3],[[4,8]]),([3,5],[[8,2]])])
        np.testing.assert_array_equal(v,[-1,5,-1,8,-1,-1])
        np.testing.assert_array_equal(n,[1,1,2,1,0,1])
        self.assertEqual(k,2)
