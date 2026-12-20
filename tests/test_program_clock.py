import unittest
import numpy as np
from program_clock import choose,OPTIONS,signal
from native_signal import DEFAULT
class ProgramTests(unittest.TestCase):
    def test_tied(self):
        random=np.random.default_rng(5)
        amp=[random.uniform(.01,.2,(5,6)) for _ in range(13)]
        y=[1,2,3,4]*3
        v,cost=choose(amp,y,DEFAULT)
        self.assertEqual(v,list(OPTIONS))
        with self.assertRaises(ValueError):choose(amp,y+[1],DEFAULT)
    def test_literal(self):
        x=np.array([[1,2,1,4,1,2]])
        self.assertEqual(signal(x,'literal')[0,0],4)
        self.assertEqual(signal(x,'MIOSA')[0,0],-2)
