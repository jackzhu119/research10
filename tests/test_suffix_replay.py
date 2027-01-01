import unittest
import numpy as np
from suffix_replay import compare,predictions


class Twin(unittest.TestCase):
    def test_unchanged(self):
        m=np.eye(3)[np.arange(12)%3];x=np.array([.1,.2,.3])
        options=predictions(m,32,218,[7,8,9,10,11],x,3.,x)
        for k,a in options.items():
            d=compare(a[-1],a[:-1])
            self.assertEqual(d['witness'],k=='exposed')
            for j,t in enumerate([7,8,9,10,11]):
                q=predictions(m[:t],32,218,[t],x,3.,x)
                np.testing.assert_equal(q[k][0],a[j])
        u=compare([0,0,1],np.empty((0,3)))
        self.assertFalse(u['testable']);self.assertIsNone(u['max_tv'])
        with self.assertRaises(ValueError):predictions(m,32,218,[6,11],x,3.,x)
        with self.assertRaises(ValueError):compare([0,0,1],[[1.,.2,0]])
        with self.assertRaises(ValueError):compare([0,0,1],[[1.,0]])
