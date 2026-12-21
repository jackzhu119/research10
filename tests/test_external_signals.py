import unittest
import numpy as np
from external_signals import observed_starts,epochs

class SourceWindows(unittest.TestCase):
    def test_start_level(self):
        for z in [0,4]:
            t,i=observed_starts(np.array([z]*10+[0,2,2,0,1,0]))
            np.testing.assert_array_equal(t,[11,14])
            self.assertEqual(i,10 if z else 0)
        with self.assertRaises(ValueError):observed_starts(np.array([4,4,2,0,1,0]))
    def test_late_window_independent_of_later_observations(self):
        generator=np.random.default_rng(137)
        x=generator.normal(size=(17,4800))
        f=lambda a:epochs(a,np.array([0,1]),np.array([250,2250]),250,5)
        v=f(x);x[:,1750:]*=-7.2;q=f(x)
        for k in ['delay','task','contrast','pre']:
            np.testing.assert_array_equal(v[k][0],q[k][0])
