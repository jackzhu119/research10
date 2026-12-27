import unittest
import numpy as np
from clockless_score import evaluate
from clockless_order import encode


class BlindAssessment(unittest.TestCase):
    def test_abstain(self):
        pi=np.array([2,0,1])
        a=evaluate(np.full(7,-1),pi)
        self.assertEqual(a['complete'],0)
        self.assertEqual(a['valid'],0)
        self.assertAlmostEqual(a['expected_order'],1/6)
        self.assertAlmostEqual(a['expected_edge'],1/3)

    def test_complete_and_partial(self):
        pi=np.array([1,0,3,2])
        u=evaluate(encode((1,np.array([1,0,3,2]),np.array([3,0,4,2]))),pi)
        self.assertEqual(u['transitions'],3)
        self.assertEqual(u['complete'],1)
        v=evaluate(encode((1,None,np.array([4,0,3,2]))),pi)
        self.assertEqual(v['transitions'],2)
        self.assertEqual(v['route'],0)
        self.assertEqual(v['valid'],1)
        self.assertEqual(v['first'],1)
        self.assertEqual(v['last'],0)
        with self.assertRaises(ValueError):evaluate(np.full(8,-1),pi)
        with self.assertRaises(ValueError):evaluate(np.full(9,-1),pi*0)
