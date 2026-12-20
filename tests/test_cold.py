import unittest
from physical_replay import impossible
from contact import Contact
import numpy as np

class Tests(unittest.TestCase):
    def test_cold_geometry(self):
        g=np.random.default_rng(90)
        for _ in range(500):
            s=Contact(2,feedback=1.5)
            for left,right in g.lognormal(-1,3,size=(151,2)):
                u=s.push([right-left,-right-left]);x,y=s.state
                self.assertLessEqual(abs(x)+y,1.e-14)
                if u is not None:break
            self.assertIn(u,(0,4))
    def test_independent_axes(self):
        k=np.arange(1,5);empty=np.ones((4,2),bool)
        np.testing.assert_equal(impossible('2D','MI',empty,k),[1,1,1,0])
        np.testing.assert_equal(impossible('2D','OSA',empty,k),[0,0,1,0])
        empty[:,0]=False
        np.testing.assert_equal(impossible('2D','MI',empty,k),[0,0,1,0])
        self.assertFalse(impossible('UD','MI',empty[:,:1],k).any())
