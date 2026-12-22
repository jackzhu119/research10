from kinematic_design import *
import unittest
class Design(unittest.TestCase):
    def test_clock(self):
        np.testing.assert_equal(timing([205,392,601,1190]),[21,22,11,12])
        self.assertEqual(bids_label(114),'right_slow_near')
        self.assertEqual(bids_label(222),'down_fast_far')
    def test_opposite(self):
        for j,k in enumerate(PAIRINGS):
            h=matchings(np.arange(1,5),k)
            self.assertTrue(h[j].all() and h.sum()==4)
            np.testing.assert_array_equal(k[k-1],np.arange(1,5))
        with self.assertRaises(ValueError):matchings([3],[7])
