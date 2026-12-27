import unittest
from math import comb
import numpy as np
from verify_multi_omission import metric


class ListMeasures(unittest.TestCase):
    def test_empty(self):
        self.assertTrue(np.isnan(metric(np.ones(20),np.zeros(20,dtype=bool))['auc']))

    def test_ceiling_and_tie(self):
        s=np.arange(76)
        y=s<4
        a=metric(np.ones(76),y)
        self.assertAlmostEqual(a['recall'],4/76)
        self.assertAlmostEqual(a['recall9'],9/76)
        self.assertAlmostEqual(a['complete'],1/comb(76,4))
        self.assertAlmostEqual(a['auc'],.5)
        self.assertEqual(metric(-s,y)['perfect'],1)
        self.assertEqual(metric(s,y)['recall'],0)

    def test_partial(self):
        s=np.arange(76)
        y=s<3
        a=metric(-s,y)
        self.assertTrue(np.isnan(a['complete']))
        self.assertEqual(a['recall'],1.)
        self.assertEqual(a['auc'],1.)
