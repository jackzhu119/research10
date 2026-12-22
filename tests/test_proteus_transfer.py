import unittest
import numpy as np
from proteus_transfer import score_pair,run_scores

class PairTests(unittest.TestCase):
    def test_fixed_scores(self):
        y=np.tile([2,1,0,1,2,0],5)
        z=np.eye(3)[y]
        q=run_scores(y,z)
        self.assertEqual(np.nanmean(q['sub_word']),1.)
        z[:,0]=10
        np.testing.assert_allclose(q['sub_word'],score_pair(y,z,1,2))
        self.assertEqual(np.isnan(q['sub_word']).sum(),10)
