import unittest
import numpy as np
from gap_prior import gap_score,insertion,evaluate_score


class Gaps(unittest.TestCase):
    def test_template(self):
        for n in range(4,28):
            for j in range(n):
                for h in [1,3,5]:
                    x=np.arange(n+2*h)*17+400
                    ix=np.r_[0:j,j+h,j+2*h+1:n+2*h]
                    t=x[ix]
                    s=gap_score(t)
                    self.assertEqual(evaluate_score(s,np.arange(n)==j),dict(top=1.,auc=1.,unique=1))
                    a,b=insertion(t,2*h)
                    np.testing.assert_array_equal(x,a)
                    np.testing.assert_array_equal(b,ix)
                    np.testing.assert_array_equal(gap_score(-t[::-1]),s[::-1])
                    np.testing.assert_allclose(gap_score(t*7-52),7*s,rtol=1.e-14)

    def test_regular(self):
        z=gap_score(np.arange(15))
        self.assertEqual(evaluate_score(z,np.arange(15)==0)['auc'],.5)
        self.assertIsNone(insertion(np.arange(15),6))
        self.assertRaises(ValueError,gap_score,[0,5,4,9])
        self.assertRaises(ValueError,gap_score,[0,5,7])
