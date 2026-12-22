import unittest,numpy as np
from cmt_clock import affine,distances
class Ranks(unittest.TestCase):
    def test_minimax(self):
        r,e=affine([100,125,150],[20,46,70])
        self.assertAlmostEqual(e,.5)
        self.assertAlmostEqual(r,1.)
        r,e=affine([1000,1500,2000],[3000,3490,3980])
        self.assertAlmostEqual(e,0.)
        self.assertAlmostEqual(r,.98)
    def test_ranks(self):
        keys=np.array([5,3,2])
        a=np.array([[5,3,2],[5,3,2],[2,3,4]])
        self.assertEqual(distances(keys,a,0)['rank'],2)
        self.assertEqual(distances(keys,a,2)['rank'],3)
        self.assertTrue(distances(keys,a[1:],0)['top'])
