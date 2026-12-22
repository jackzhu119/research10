import unittest
import numpy as np
from terminal_log import frame,measured

class TerminalTests(unittest.TestCase):
    def test_observed(self):
        s=frame('D',0,1,'LR','MI',np.array([1,2,1,1,1,2,2]),np.array([1,2,0,0,1,0,-1]),
              np.array([1,3,3,3,1,3,1]),3)
        self.assertEqual(s.valid.sum(),4)
        self.assertEqual(s.paired.sum(),6)
        t=measured(s[s.valid])
        self.assertAlmostEqual(t['min_acc'],.75)
        self.assertGreater(t['result_bits'],t['min_bits'])
    def test_subchance(self):
        s=frame('D',0,1,'LR','MI',np.array([1,2]),np.array([2,1]),np.array([2,3]),5)
        t=measured(s);self.assertEqual(t['min_acc'],.5)
        self.assertEqual(t['result_acc'],1)
