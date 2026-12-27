import unittest
from math import lcm
import numpy as np
from balanced_roles import grid,direct,evaluate,equal_counts,risk
from reciprocal_auc import fixed_auc


class Roles(unittest.TestCase):
    def test_prefix_and_reproducibility(self):
        for r,c in ((2,6),(6,5),(6,6),(10,4)):
            a=grid(r,c,2*r*c,np.random.default_rng(7))
            np.testing.assert_equal(grid(r,c,r*c,np.random.default_rng(7)),a[:r*c])
            for j in range(1,2*r*c+1):
                b=a[:j]
                for v,size in [(b[:,0],r),(b[:,1],c),(b[:,0]*c+b[:,1],r*c)]:
                    self.assertLessEqual(np.ptp(np.bincount(v,minlength=size)),1)
                self.assertEqual(evaluate(j,r,c),evaluate(j,r,c,events=b))

    def test_both_layers(self):
        z=evaluate(6,6,6)
        self.assertEqual(z['event_max_auc'],.5)
        self.assertAlmostEqual(z['command_max_auc'],13/14)
        self.assertAlmostEqual(z['max_top1'],1/6)
        self.assertEqual(evaluate(36,6,6)['command_max_auc'],.5)
        z=evaluate(30,6,5)
        self.assertAlmostEqual(z['event_max_auc'],19/36)
        self.assertEqual(z['within_family_max_auc'],.5)
        self.assertEqual(z['command_max_auc'],.5)

    def test_direct(self):
        for k in (4,6,10):
            y=direct(k,35,np.random.default_rng(2))
            for n in range(1,len(y)+1):
                f=np.bincount(y[:n],minlength=k)
                W=f[:,None]*(1-np.eye(k))
                self.assertAlmostEqual(risk(equal_counts(k,n),n),fixed_auc(W,f))
        with self.assertRaises(ValueError):grid(1,2,3,np.random.default_rng())
        with self.assertRaises(ValueError):risk([1,1,1],1)
        with self.assertRaises(ValueError):evaluate(2,5,6,events=np.array([[5,1],[0,3]]))

if __name__=='__main__':unittest.main()
