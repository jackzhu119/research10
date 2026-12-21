import unittest
import numpy as np
from hidden_trial import schedule,candidates,Axes,fingerprint
class HiddenTests(unittest.TestCase):
    def test_clock_only(self):
        q=Axes(route='H')
        a=np.zeros((151,1))
        a[:20,0]=1
        seq=[(np.tile([[.1],[.2]],(40,1)),2)]
        x=candidates(a,dict(fresh=q),seq)
        self.assertEqual(len(x),3)
        self.assertTrue(all(p.plausible for p in x))
        self.assertNotEqual(fingerprint(x[1].memory),fingerprint(x[2].memory))
        self.assertFalse(any(q.memory[0].samples))
        self.assertFalse(candidates(a[:-1],dict(fresh=q),seq)[1].plausible)
    def test_schedule(self):
        self.assertEqual(schedule([3,2,1,1],2),4)
        self.assertIsNone(schedule([4,4,1],2))
        self.assertEqual(schedule([1],1),2)
