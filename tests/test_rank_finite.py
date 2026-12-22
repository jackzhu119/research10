import unittest
from fractions import Fraction as F
from rank_finite import example,multi,poly,toy

class FiniteTests(unittest.TestCase):
    def test_poly(self):
        self.assertEqual(poly([F(-1),F(1)]),F(2,3))
        a=example()
        self.assertLess(a[9]['discrete'],min(a[0]['discrete'],a[-1]['discrete']))
    def test_multi(self):
        self.assertEqual(len(multi(4)),4)
    def test_carry(self):
        self.assertAlmostEqual(toy(3,'history')[0]['mean'],1.)
        self.assertGreater(toy(3,'parity')[0]['naive_mean'],1.)
