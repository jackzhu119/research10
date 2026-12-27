import unittest
import numpy as np
from pulse_integrity import pulses

class TestPulses(unittest.TestCase):
    def test_id_and_role(self):
        a,b=pulses([60,60,0,38,0,184,0,102,102,102,0,21,0,102])
        self.assertEqual(b,[(3,1,38)])
        self.assertEqual([s for s,_ in a],[7,13])
        np.testing.assert_array_equal(a[0][1],[[0,2,0,1],[5,1,10,2]])
        np.testing.assert_array_equal(a[1][1],[[11,1,1,0]])

    def test_raw_transitions(self):
        a,_=pulses([60,20,20,0,102])
        self.assertEqual(len(a[0][1]),2)
        with self.assertRaises(ValueError):pulses([0,102,20])
        with self.assertRaises(AssertionError):pulses([0.,21.5,0.,102.])
if __name__=='__main__':unittest.main()
