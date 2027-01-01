import numpy as np
import unittest
from grid_identity import encoding


class GridIdentity(unittest.TestCase):
    def test_every_key(self):
        for h,w in [(1,1),(1,5),(6,6),(9,8),(8,9)]:
            y=np.arange(1,h*w+1,dtype=np.uint32)
            a,b=divmod(y-1,w)
            z=encoding(y,1+a,1+b,h,w)
            self.assertEqual(z['mode'],'ordinary')
            np.testing.assert_array_equal(z['coordinate_code'],y)
            a,b=divmod(y,w)
            u=encoding(y,1+a,1+b,h,w)
            self.assertEqual(u['mode'],'quotient')
            self.assertEqual(int(u['valid_position'].sum()),h*w-1)
            self.assertEqual(u['coordinate_code'][-1],0)
            np.testing.assert_array_equal(u['coordinate_code'][:-1],y[:-1]+1)

    def test_errors_and_boundary(self):
        z=encoding([1,2,3,7,0],[1,1,1,3,0],[1,3,4,1,0],2,3)
        self.assertEqual(z['mode'],'mixed_or_missing')
        np.testing.assert_array_equal(z['valid_position'],[1,1,0,0,0])
        np.testing.assert_array_equal(z['inconsistent'],[0,0,1,1,1])
        for a in [np.array([True]),[1.],[-1],[1,2],[2**38]]:
            with self.assertRaises(ValueError):encoding(a,[1],[1],2,2)
        with self.assertRaises(ValueError):encoding([1],[1],[1],1,0)
