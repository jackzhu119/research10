import unittest
import numpy as np
from periodic_distance import components,diagnose,crops,evaluate
class Tests(unittest.TestCase):
    def test_identification(self):
        rng=np.random.default_rng(23)
        a,b,c=rng.uniform(-1,1,(3,120))
        for j in range(4):
            x=a[:,None]+b[:,None]*[1,0,1,0]+np.abs(c[:,None])*np.eye(4)[j]
            for shift in range(4):
                d=components(np.roll(x,shift,axis=1))
                np.testing.assert_allclose(d['lower'],(-1)**shift*b,atol=1.e-14)
                np.testing.assert_allclose(d['equal'],(-1)**shift*(b+(-1)**j*np.abs(c)/2),atol=1.e-14)
                np.testing.assert_allclose(d['equal']-d['lower'],(d['even_spread']-d['odd_spread'])/2,atol=1.e-14)
    def test_failure_modes(self):
        self.assertLess(components(np.array([3,1,3,1])+[0,7,0,7])['lower'],0)
        self.assertLess(components(np.array([3,1,3,1])-[3,0,0,0])['lower'],0)
    def test_crops(self):
        edges=np.tile([3.,1,3,12],18)
        a=np.r_[0,np.cumsum(np.sqrt(edges))][:,None]
        d=diagnose(crops(a))
        np.testing.assert_array_equal(evaluate(d['lower']),100.)
        np.testing.assert_array_equal(evaluate(d['equal']),0.)
        np.testing.assert_array_equal(evaluate(np.zeros(4)),50.)
        with self.assertRaises(ValueError):diagnose(a[:72])
        with self.assertRaises(ValueError):crops(a[:4])
        with self.assertRaises(ValueError):components(np.zeros(3))
