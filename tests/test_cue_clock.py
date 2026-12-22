import unittest
import numpy as np
from cue_clock import response,epochs,EDGES
class Clock(unittest.TestCase):
    def test_different_origins(self):
        t=200*np.arange(5,5+20*28,28)
        x=np.random.default_rng(3).normal(size=(4,20*28*200))
        for j in [-2,10,11]:
            x[0,t[:,None]+j*200+np.arange(17,65)]+=8
        a,h=response(x,t)
        self.assertEqual(a.shape,(7,2,4,64))
        np.testing.assert_array_equal(EDGES[h>h.mean()],[-2,10,11])
    def test_bounds(self):
        x=np.zeros((2,800));q=np.array([400])
        self.assertEqual(epochs(x,q,-2).shape,(1,2,200))
        with self.assertRaises(ValueError):epochs(x,q,-3)
