import unittest
import numpy as np
from fractions import Fraction as F
from censored_design import evidence,profile_law,profile,paired_law
from censored_finite import finite,integrated

class CensoredDesignTests(unittest.TestCase):
    def test_profile(self):
        y=[1,0,0,1,1,0]
        p=profile_law(y,profile(y),True)
        self.assertEqual(p,[F(1),F(1,2),F(1,2),F(1),F(1),F(0)])
        with self.assertRaises(ValueError):profile_law([1,1,1],profile(y))
    def test_causal(self):
        y=[1,0,1,0,0,1]
        np.testing.assert_array_equal(evidence(y,paired_law(y),np.linspace(.15,.9,6))[1::2],0.)
        with self.assertRaises(ValueError):evidence(y,np.ones(6),np.full(6,.5))
        with self.assertRaises(ValueError):paired_law([0,0])
        np.testing.assert_array_equal(evidence(y,profile_law(y),np.full(6,.5)),0.)
    def test_exact(self):
        rows=finite(3)
        self.assertEqual(rows[4]['endpoint'],1)
        self.assertGreater(rows[4]['wrong_fair'],1)
        self.assertGreater(rows[6]['endpoint'],1)
        self.assertEqual(len(integrated(3)),8)
