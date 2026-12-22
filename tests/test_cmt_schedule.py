import unittest
import numpy as np
from cmt_schedule import prefix,expected
from grip_native import expected as three
class ScheduleTest(unittest.TestCase):
    def test_combinatorics(self):
        for m in (1,2,4,10):
            v,h=expected(3,m);np.testing.assert_allclose(three(m),v)
            self.assertAlmostEqual(h[0],0)
            self.assertAlmostEqual(h[-1],np.log(3))
        v,h=expected(2,2)
        np.testing.assert_allclose(v,[.5,2/3,2/3,1])
    def test_template(self):
        train=np.array([[0,1,0],[1,0,1]])
        p,k=prefix(train,[0,0,1],2)
        np.testing.assert_array_equal(k,[2,1,0])
        np.testing.assert_allclose(p,[[.5,.5],[0,1],[.5,.5]])
        self.assertTrue(np.array_equal(prefix(train,[0,1,0],2)[0][:2],p[:2]))
