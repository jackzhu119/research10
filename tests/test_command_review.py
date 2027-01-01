import unittest
from fractions import Fraction
import numpy as np
from command_review import support,review,exact_tail


class Review(unittest.TestCase):
    def test_direction(self):
        x=np.array([[0,2,1],[2,2,2],[2,3,7],[0,2,1]])
        k=np.array([0,1,2,1])
        y=support(x,k)
        self.assertTrue(y[0]>0 and y[1]==0 and y[2]<0 and y[3]<0)
        self.assertEqual(y[2],support(x)[2])
        np.testing.assert_allclose(y,support(100*x+26,k))
        np.testing.assert_array_equal(review(y),[1,0,0,0])
        np.testing.assert_array_equal(review(np.ones((3,2))),np.ones((3,2))/2)

    def test_tail(self):
        self.assertEqual(exact_tail([1,1],2,1),Fraction(3,4))
        self.assertEqual(exact_tail([0,1,2,3],3,3),Fraction(2,9))
        self.assertEqual(exact_tail([2,2,0],2,3),0)
        self.assertEqual(exact_tail([0,1,1],2,0),1)

    def test_invalid(self):
        for x in [[],[1],[3],[-1],[1.5]]:
            if x!=[1]:
                with self.assertRaises(ValueError):support([[0,1]],x)
        with self.assertRaises(ValueError):exact_tail([3],2,1)
        with self.assertRaises(ValueError):review([np.nan])
        with self.assertRaises(ValueError):support([[1]])
