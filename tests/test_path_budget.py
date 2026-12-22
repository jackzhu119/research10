import unittest
import numpy as np
from path_budget import account,family,enumerate_case

class Budget(unittest.TestCase):
    def test_increment(self):
        for name in ['one_index','wrong','permutation']:
            _,a=enumerate_case(name)
            np.testing.assert_allclose(a[3],0,atol=1.e-12)
            if name=='one_index':
                self.assertGreater(a[0].sum(),4*a[-1].sum())
                self.assertAlmostEqual(a[4,1:].sum(),0.)
            if name=='wrong':self.assertLess(a[-2].sum(),0)
    def test_joint(self):
        _,a=enumerate_case('exact')
        self.assertAlmostEqual(a[-2].sum(),np.log(8))
        self.assertAlmostEqual(a[4].sum(),0.)
        r,b=enumerate_case('history')
        self.assertLess(r['most_negative_refinement'],-.2)
        self.assertGreater(b[3].sum(),0.)
    def test_future(self):
        bank,w,_,gen=family('pending')
        v=gen[:,:,0].copy();v[0,0]+=.01
        with self.assertRaises(ValueError):account(bank,w,v,0)
