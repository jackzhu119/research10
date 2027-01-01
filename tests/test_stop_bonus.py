import unittest
from stop_bonus import bonus,attach
import numpy as np


class StopTest(unittest.TestCase):
    def test_known(self):
        u=bonus([.25]*4,[1,0,1,0],[.25]*4)
        self.assertAlmostEqual(u,np.log(3))
        self.assertAlmostEqual(bonus([.2,.8],[1,0],[2,2]),0.)
        self.assertAlmostEqual(bonus([.2,.2],[0,1],[4,1]),0.)
        np.testing.assert_allclose(attach([[1,1,1,1]],[[0,1,0,0]],u),[[1,1+np.log(3),1,1]])

    def test_domain(self):
        for f,y,w in [([0,.5],[0,1],[1,1]),([.3,.1],[0,0],[1,1]),([.2,.3],[0,1],[1,-1]),
               ([1,.5],[0,1],[1,1]),([.2,.5],[0,1],[1]),([.5,.4],[1,2],[1,1])]:
            with self.assertRaises(ValueError):bonus(f,y,w)
        with self.assertRaises(ValueError):attach([[.1,.2]],[[0,0]],1)
