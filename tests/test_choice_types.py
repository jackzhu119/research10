import unittest
from itertools import product
from collections import Counter
import numpy as np
from choice_types import trails,det,stack_encode,law,raw_law

class TypeTest(unittest.TestCase):
    def test_integer(self):
        self.assertEqual(det([]),1)
        self.assertEqual(det([[0,2],[2,0]]),-4)
        self.assertEqual(trails({},1,1),1)
        self.assertEqual(trails({},1,2),0)
        self.assertEqual(trails({(1,1):5,(2,2):5},1,1),0)
        self.assertEqual(trails({(2,2):5},1,1),0)
        self.assertEqual(trails({(5,5):5},5,5),1)
        self.assertEqual(trails({(5,1):1},5,5),0)
        self.assertEqual(trails({(0,1):2,(1,0):2,(1,1):2},0,0),3)
        with self.assertRaises(ValueError):trails({(1,1):-1},1,1)
    def test_forced_last_exit(self):
        r=law([0,0,1],2,1)
        np.testing.assert_equal(r['p'][1],[1,0])
        np.testing.assert_equal(r['proportions'][1],[.5,.5])
        self.assertTrue(r['nonlocal_law'][1])
        self.assertEqual(r['bits'],0)
    def test_rank(self):
        y=[2,1,1,0,3,0,2,2]
        z,o=stack_encode(y,4)
        np.testing.assert_equal(z,[-1]*4+[3,1,3,0])
        np.testing.assert_equal(o[4],[0,1,2,3])
        np.testing.assert_equal(o[4:, :][range(4),z[4:]],y[4:])
        self.assertEqual(law([1,1,1],4,2,True)['bits'],0.)
        alt=[2,1,1,0,1,1,1,1];a,b=stack_encode(alt,4)
        np.testing.assert_equal(o[:5],b[:5])
    def test_conditioned_on_prefix(self):
        z=law([1,1,0,0,1,0],2,0)
        np.testing.assert_allclose(z['bits'],np.log2(20))
        z=law([1]*3,2,5);self.assertFalse(z['active'].any())
        with self.assertRaises(ValueError):law([1,-1,0],2,1)
    def test_exhaustive_small(self):
        for k in range(3):
            paths=Counter()
            for x in product(range(3),repeat=5):
                key=x[:k],tuple(sorted(Counter(x[i:i+k+1]for i in range(5-k)).items()))
                paths[key]+=1
            for x in product(range(3),repeat=5):
                key=x[:k],tuple(sorted(Counter(x[i:i+k+1]for i in range(5-k)).items()))
                self.assertEqual(next(raw_law(x,3,k))[1],paths[key])
