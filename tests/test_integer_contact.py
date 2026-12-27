import unittest
from math import factorial
import numpy as np
from integer_contact import certificate
from verify_random_rotations import brute


class WholeNumbers(unittest.TestCase):
    def test_direct(self):
        rng=np.random.default_rng(562)
        for m,k in [(2,4),(3,1),(3,3),(4,2)]:
            n=m*k;group=np.arange(n)//m
            for x in range(4):
                z=np.triu((rng.random((n,n))<x/3)&(abs(group[:,None]-group)<=1),1)
                g=z|z.T
                d=certificate(g,m)
                mass,rate,cases=brute(1,m,k,g)
                self.assertEqual(cases,d['cases'])
                self.assertEqual(cases,factorial(m)**k*k**m)
                np.testing.assert_array_equal(d['tally'],np.rint(mass*cases))
                self.assertAlmostEqual(rate,d['numerator']/d['denominator'])
                self.assertEqual(d['credits']*d['denominator'],d['unit']*d['cases']*d['numerator'])
