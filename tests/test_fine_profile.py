from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'audit'))
from fine_profile import spectral

class NoPower(unittest.TestCase):
    def test_constant(self):
        x=np.random.default_rng(190).normal(size=(5000,4))
        z=x.copy();z[:,1]=2
        k=spectral(x,z)
        self.assertEqual(k['constant'],1)
        self.assertAlmostEqual(k['task'],1.)
        self.assertAlmostEqual(k['high'],1.)
        with self.assertRaises(ValueError):spectral(x,z*0)
