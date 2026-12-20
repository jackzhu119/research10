import unittest
import numpy as np
from marked_eval import montage
class Tests(unittest.TestCase):
    def test_exclusion(self):
        q=np.zeros(10,bool);q[[1,4,5]]=True
        ref=montage(q,'native')
        a=montage(q,'remove');b=montage(q,'redistribute')
        for x in (a,b):
            np.testing.assert_array_equal(x[1],ref[1])
            self.assertEqual(x[1,5],1.)
            self.assertEqual(x[0,1],0.)
        self.assertEqual(a[0,2],-.25)
        self.assertEqual(b[0,2],-.5)
        np.testing.assert_array_equal(b.sum(1),0.)
