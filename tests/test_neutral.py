import unittest
import numpy as np
from neutral_start import Relative
from contact import Contact

class Tests(unittest.TestCase):
    def test_certificate(self):
        rng=np.random.default_rng(98)
        worst=np.zeros((18,2));worst[0,:]=1.
        for a in [worst,*rng.lognormal(0.,2.,size=(120,18,2))]:
            f=Relative.fit(a)
            s=f.control(a)
            np.testing.assert_allclose(s.mean(0),0.,atol=1.e-14)
            self.assertAlmostEqual((s*s).sum(1).mean(),2.)
            self.assertEqual(f.worst_ticks(),81)
            for code in range(1,5):
                m=Contact(feedback=1.5)
                v=f.control(f.constant_input(code))
                while m.push(v) is None:pass
                self.assertEqual(m.result,code)
                self.assertLessEqual(m.tick,81)
                self.assertEqual(m.tick,f.ticks())
        self.assertEqual(Relative.fit(worst).ticks(),81)
    def test_invariances(self):
        r=np.random.default_rng(982)
        ref=r.uniform(.001,45.,(18,2));a=r.lognormal(size=(100,2))
        z=Relative.fit(ref).control(a)
        g=np.array([.0021,3482.2])
        np.testing.assert_allclose(Relative.fit(ref*g).control(a*g),z)
        np.testing.assert_allclose(Relative.fit(ref[:,::-1]).control(a[:,::-1]),z*[-1,1])
        np.testing.assert_equal(Relative.fit(ref).control(a[0]),z[0])
        for u in [np.ones((18,2)),np.zeros((18,2)),np.array([[1,np.nan],[1,2.]])]:
            with self.assertRaises(ValueError):Relative.fit(u)
