import unittest
import numpy as np
from typing_dose import all_doses,assess


class PrefixTests(unittest.TestCase):
    def test_doses(self):
        rng=np.random.default_rng(77)
        m=np.tile(np.eye(7,dtype=bool),(3,20,1))
        z=rng.normal(size=(3,140))
        y=all_doses(m,z.ravel(),14)
        for i,t in enumerate(y,1):
            np.testing.assert_allclose(t,z[:,:14*i].reshape(3,2*i,7).mean(1))
        m[1,2,1]=True
        with self.assertRaises(ValueError):all_doses(m,z.ravel(),14)

    def test_tied_prefix(self):
        a=np.ones((2,3,4))
        labels=np.array([[0,1,2],[1,0,2]])
        prior=np.eye(4)[labels].mean(0)
        v=assess(a,labels,prior)
        self.assertEqual(v['wave'],.25)
        self.assertAlmostEqual(v['limited'],1/3)
        self.assertAlmostEqual(v['joint'],2/3)
        self.assertEqual(v['matched'],.5)
        self.assertEqual(v['prior_matched'],.5)
        self.assertEqual(v['joint_matched'],.5)
        self.assertEqual(v['tied_wave'],1)
        prior[0,1]=0
        with self.assertRaises(ValueError):assess(a,labels,prior)
