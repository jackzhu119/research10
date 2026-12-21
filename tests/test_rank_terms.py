import unittest
import numpy as np
from rank_terms import align,breakdown,person

class Rank(unittest.TestCase):
    def test_ties(self):
        for n in [4,7,12]:
            y=(np.arange(n)%3==0).astype(int)
            v=np.zeros(len(y))
            r=breakdown(y,v,v)
            self.assertEqual(r['proximity'].sum(),0.)
            self.assertEqual(r['rank'].mean(),.5)
            r=breakdown(y,2*y-1,1-2*y)
            self.assertEqual(r['rank'].mean(),1.)
            self.assertEqual(r['class_gain'].mean(),.25)
    def test_support(self):
        y=np.array([0,1,1,0,0,0,0,1,1]);order,c=align(y,[np.arange(6),np.arange(6,9)])
        self.assertEqual((c['violations'],c['tails'],c['pure'],c['used']),(1,1,1,2))
        s=np.random.default_rng(3).standard_normal(len(y))
        self.assertLess(person(y,s,order,'second')['identity'],1.e-12)
