import unittest
from grip_extract import summaries,stacked,CHANNELS
from grip_native import intervals,PHASES
from types import SimpleNamespace
import numpy as np
class TestGripSlices(unittest.TestCase):
    def test_clock(self):
        a=SimpleNamespace(led=1999,off=6999,touch=3000,lift=3400)
        p=intervals(a)
        self.assertEqual(set(p),set(PHASES))
        self.assertEqual(p['touch_pre'],slice(2500,3000))
        a.touch=-1;a.lift=-1
        self.assertFalse('lift_pre'in intervals(a))
    def test_power(self):
        x=np.random.default_rng(1401).normal(size=(6,31,500))
        m,e,z=summaries(x)
        a,b,d=summaries(x+10)
        np.testing.assert_allclose(m,a,atol=1e-10)
        np.testing.assert_allclose(z,d,atol=1e-10)
        np.testing.assert_allclose(e,b,atol=1e-10)
        self.assertEqual(m.shape,(6,len(CHANNELS),6))
if __name__=='__main__':unittest.main()
