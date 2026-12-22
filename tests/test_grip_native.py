import numpy as np
import unittest
from itertools import permutations
from grip_native import frame,interval,expected,quota
from choice_logit import tie_score
class GripTest(unittest.TestCase):
    def test_support(self):
        self.assertEqual(frame(np.array([])),-1)
        self.assertEqual(frame(2000),1999)
        self.assertEqual(interval(0,500),slice(0,500))
        with self.assertRaises(ValueError):interval(-1,499)
        with self.assertRaises(ValueError):interval(8600,9100)
    def test_exact(self):
        a=[]
        for y in set(permutations([0,1,2]*2)):
            q=quota(y,per=2)
            a.append(tie_score(q,y))
        np.testing.assert_allclose(np.mean(a,axis=0),expected(2))
        self.assertEqual(expected()[-1],1)
        with self.assertRaises(ValueError):quota([1,1,1],per=2)
if __name__=='__main__':unittest.main()
