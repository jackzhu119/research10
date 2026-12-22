import unittest
import numpy as np
from separated_replay import views,control
class TestSplit(unittest.TestCase):
    def test_pair(self):
        z={k:np.arange(40) for k in ['task','pre','late','aux_task','aux_pre','aux_late','pause','aux_pause','y','cue']}
        a=views(z,0,20);b=views(z,20,40)
        np.testing.assert_array_equal(a['pause'],np.arange(19))
        np.testing.assert_array_equal(b['last'],np.arange(21,40))
        self.assertEqual(b['aux_pause'][0],20)
        with self.assertRaises(ValueError):views(z,3,18)
    def test_zero_controls(self):
        x=np.zeros((20,3));x[:,1]=np.arange(20)
        a,b,w=control(x,np.arange(20)%2,x)
        self.assertTrue(np.isfinite(a).all() and np.isfinite(b).all())
