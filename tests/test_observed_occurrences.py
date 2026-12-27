import unittest
import numpy as np
from observed_occurrences import occurrences


class OccurrenceTests(unittest.TestCase):
    def test_real_ids(self):
        y=np.tile(np.arange(8),(5,6,1))
        y[2,1,5],y[2,2,4]=y[2,2,4],y[2,1,5]
        positions=occurrences(y)
        self.assertEqual(positions.shape,(5,8,6))
        self.assertTrue((np.diff(positions,axis=-1)>0).all())
        for i in range(8):
            np.testing.assert_array_equal(positions[:,i].ravel(),np.flatnonzero(y.ravel()==i))
        y[1,1,5]=4
        with self.assertRaises(ValueError):occurrences(y)
        y[0,0,4]=2
        with self.assertRaises(ValueError):occurrences(y)
