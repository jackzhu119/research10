import unittest
import numpy as np
from coarse_finite import timed,arbitrary,random_cases,graph_of
from coarse_time import frontier,log_certificate
from coarse_graph import solve,certify,information

class CoarseTests(unittest.TestCase):
    def test_graph(self):
        self.assertEqual(arbitrary(2,2)['relations'],16)
        self.assertEqual(len(random_cases(3)),3)
    def test_unequal(self):
        self.assertLess(timed(2,1)['info_max_error'],1.e-12)
        with self.assertRaises(ValueError):frontier([0.5],[10],1)
    def test_timeout(self):
        x=[0,2,np.inf];y=[0,1,2,np.inf]
        a=frontier(x,y,1)
        self.assertAlmostEqual(a.info(),0.)
        b=frontier([1,1],[1,1],1)
        self.assertAlmostEqual(b.info(),1.)
        self.assertAlmostEqual(log_certificate(*b.scores([1],[1])),1.)
        c=frontier([0,2],[1,1],0)
        self.assertEqual(c.info(),0.)
    def test_graph_limits(self):
        e=np.array([[1,0],[1,1]],bool);p=[2,1];q=[1,2]
        self.assertGreater(information(certify(solve(p,q,e),p,q,e)),0)
        self.assertEqual(information(certify(solve(q,p,e),q,p,e)),0)
