import unittest
import numpy as np
from rank_transfer import decomposition,trajectory


class ExternalRankTests(unittest.TestCase):
    def test_loss_accounting(self):
        z=np.array([2,1,1,0],float)
        h=np.array([0,1,1,0])
        q=decomposition(z,0,h)
        self.assertEqual(q['loss'],1)
        self.assertEqual(q['repair'],0)
        self.assertEqual(q['net'],-1)
        self.assertEqual(q['net_expected'],-1)
        q=decomposition(z,1,h)
        self.assertEqual(q['repair'],.5)
        self.assertEqual(q['loss'],0)
        self.assertEqual(q['net'],.5)
        with self.assertRaises(ValueError):decomposition(z,1,np.zeros_like(h))

    def test_grid_roster(self):
        z=np.arange(36)
        r=np.concatenate([np.arange(6)[:,None]==z[None]//6,np.arange(6)[:,None]==z[None]%6])
        m=np.tile(r,(3,1))
        a=list(trajectory(m,np.arange(len(m),dtype=float)))
        self.assertEqual([b for n,b,s in a],[2,4,6])
        np.testing.assert_allclose(a[0][-1],(z//6+z%6+6)/2)
        m[0]=m[1]
        with self.assertRaises(ValueError):list(trajectory(m,np.ones(36)))

    def test_single_odd(self):
        p=np.tile(np.eye(36),(5,1))
        a=list(trajectory(p,np.ones(len(p))))
        self.assertEqual([b for n,b,s in a],[2,4,5])
