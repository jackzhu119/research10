import unittest
import numpy as np
from path_certificate import bound
from certified_order import certificate
from verify_path_certificate import brute


class Bound(unittest.TestCase):
    def test_different_costs(self):
        e=np.array([[0,1,2],[1,2,3],[0,2,5],[3,4,6],[4,5,6],[3,5,12],[4,1,13]])
        self.assertNotEqual(certificate(6,e,2,3)['status'],'certified')
        z=bound(6,e,2,3,width=20)
        self.assertEqual(z['status'],'certified')
        self.assertEqual(z['cost'],17)
        self.assertNotEqual(bound(6,e[[0,1,3,4,5]],2,3,width=20)['status'],'certified')

    def test_brute(self):
        a=brute(80)
        self.assertTrue(all(r['wrong']==0 for r in a))
        self.assertTrue(all(r['global_bound']<=r['distinct_bound']<=r['unique'] for r in a))
