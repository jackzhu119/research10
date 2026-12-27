import unittest
import numpy as np
from feedback_substitution import substitute,auc


class DisplacedHistory(unittest.TestCase):
    def test_exclusion(self):
        d={2:np.arange(14),3:np.arange(7,21),5:np.arange(14,28),8:np.arange(12,26)}
        z=substitute(d[3],d,2,3)
        self.assertEqual(z.shape,(3,14))
        np.testing.assert_array_equal(z[0],[1]*7+[0]*7)
        np.testing.assert_array_equal(z[1],[0]*7+[1]*7)
        self.assertRaises(ValueError,substitute,d[3],d,3,3)
        self.assertRaises(ValueError,substitute,d[3],d,4,3)

    def test_credit(self):
        g=np.random.default_rng(523)
        z=g.integers(0,4,size=(12,14)).astype(float)
        for i in range(14):
            y=np.arange(14)==i
            a=auc(z,y)
            for row,v in zip(z,a):
                u=np.mean([1 if row[i]>q else 0 if row[i]<q else .5 for q in row[~y]])
                self.assertAlmostEqual(u,v)
