import unittest
import numpy as np
from rank_measured import run_value,controls

class RankPaths(unittest.TestCase):
    def test_signal(self):
        y=np.tile([1,0,0,1],10)
        d=run_value(y,2*y-1,controls(20)['swap'])
        self.assertGreater(d['current']['minimum'][-1],0)
        self.assertEqual(d['combined']['minimum'][-1],d['current']['minimum'][-1])
        self.assertEqual(d['clock']['minimum'][-1],0.)
