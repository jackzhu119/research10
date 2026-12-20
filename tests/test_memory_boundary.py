import unittest
import numpy as np
from clock_exit import Epochs
from memory_boundary import contrast,boundary
class TestBoundary(unittest.TestCase):
    def test_quadratic(self):
        t=np.arange(1500)
        self.assertAlmostEqual(contrast(1+t+t*t,750)[0],0.,12)
        z=np.zeros(1500);z[625:750]=1
        self.assertGreater(contrast(z,750)[0],0)
        self.assertIsNone(contrast(z[:999],750))
    def test_chronology(self):
        r=np.repeat([1,2,3],32)
        y=np.tile(np.arange(1,5),24)
        rng=np.random.default_rng(44)
        x=[rng.normal(size=(100,2)) for j in r]
        a=Epochs(r,y,np.full(len(r),100),x,0)
        law=('carry','HH',750)
        u,v=boundary(a,law)
        self.assertTrue(np.isfinite(u[63]).all())
        a.x[63]*=5
        a.command[63]=1
        now,counts=boundary(a,law)
        np.testing.assert_array_equal(u[:64],now[:64])
        self.assertFalse(np.allclose(u[-1],now[-1]))
