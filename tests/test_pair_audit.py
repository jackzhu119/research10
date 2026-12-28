import unittest
import numpy as np
from pair_audit import assess,contacts,compare
from verify_pair_audit import audit


class Risk(unittest.TestCase):
    def test_exhaustive(self):
        out=audit()
        self.assertEqual(len(out),240)
        self.assertEqual(sum(r[2]for r in out),276264)
        self.assertLess(max(r[-1]for r in out),1.e-11)

    def test_split_condition(self):
        t=np.array([True,False])
        x=np.array([0.,1.])
        g=np.array([[0,1],[1,0]],bool)
        z=assess([(t,x,g)]*3,5)
        self.assertEqual(z['within']['change'],0)
        self.assertAlmostEqual(z['between']['change'],.8)
        self.assertAlmostEqual(z['all']['change'],.8*2/3)
        self.assertAlmostEqual(z['between']['contact'],.9)
        self.assertAlmostEqual(assess([(t,x,g)]*3,5,1)['between']['joint'],.4)

    def test_shared(self):
        t=np.array([True,True,False,False])
        x=np.array([2.,1.,3.,0.])
        g=~np.eye(4,dtype=bool)
        z=assess([(t,x,g)])
        self.assertIsNone(z['between'])
        self.assertEqual(z['all']['change'],0.)
        self.assertEqual(z['all']['contact'],.5)

    def test_no_targets(self):
        a=(np.array([False]),np.array([3]),np.zeros((1,1),bool))
        r=assess([a])
        self.assertTrue(all(z is None for z in r.values()))
        with self.assertRaises(ValueError):assess([a],penalty=-2)
        with self.assertRaises(ValueError):assess([])

    def test_training_only(self):
        e=np.array([[0,1],[1,3],[0,3],[2,3]])
        np.testing.assert_array_equal(contacts(e,np.array([0,1]),np.array([False,True]),4),
                                      np.array([True,False,False,True]))
        bad=np.array([0,1,2,3])
        with self.assertRaises(ValueError):contacts(e,bad,bad>1,3)
