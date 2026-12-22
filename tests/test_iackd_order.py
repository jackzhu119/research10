import unittest
import numpy as np
from iackd_order import rank_residual,before
class OrderTest(unittest.TestCase):
    def test_lookup_has_no_first_label_before_start(self):
        np.testing.assert_array_equal(before([2,5,10],[0,2,4.99,5,10,30]),[-1,0,0,1,2,2])
        with self.assertRaises(ValueError):before([2,1],[0])
    def test_rank_at_repetition_and_randomization(self):
        q=np.array([-1,-1,1,1]);c=np.array([-1,1,-1,1]);t=np.arange(4)
        self.assertEqual(rank_residual(t,q,c),0)
        self.assertEqual(rank_residual(np.repeat(t,4),np.tile(q,4),np.tile(c,4)),3)
