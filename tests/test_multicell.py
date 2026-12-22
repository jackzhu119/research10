import unittest
from itertools import permutations,product
import numpy as np
from multicell import conditional,rank_audit

class MulticellTests(unittest.TestCase):
    def test_history(self):
        out=[]
        for seq in product(permutations([0,1,2]),repeat=3):
            y=np.array(seq).T.ravel()
            z=np.eye(3)[np.r_[1,y[:-1]]]
            out.append(np.exp(rank_audit(y,z,np.arange(9)%3)['log_e'].sum()))
        self.assertAlmostEqual(np.mean(out),1.)
    def test_placement(self):
        y=np.tile([1,0,2],3);g=np.arange(9)%3
        q=rank_audit(y,np.eye(3)[y],g)
        np.testing.assert_array_equal(q['log_e'],0.)
        np.testing.assert_array_equal(q['accuracy'],1.)
