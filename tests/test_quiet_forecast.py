import unittest
from types import SimpleNamespace
from quiet_forecast import forecast
from rest_state import State


class TestQuietSign(unittest.TestCase):
    def state(self,v,fs=160,s='C3',tag='a'):
        return State(SimpleNamespace(d=5,sha=tag),[v],fs,s)

    def test_absolute(self):
        for u,v in [(2,'left'),(-3,'right'),(0,'tie')]:
            a=forecast(self.state(u))
            self.assertEqual(a['lower_recall'],v)
            self.assertNotIn('change_sign',a)

    def test_change(self):
        for a,b,expect in [(-.1,-.3,1),(.11,.11,0),(-.1,.3,-1)]:
            f=forecast(self.state(a),self.state(b))
            self.assertEqual(f['change_sign'],expect)

    def test_consistency(self):
        for x in [self.state(1,s='C4'),self.state(1,fs=250),self.state(1,tag='b'),0]:
            with self.assertRaises(ValueError):forecast(self.state(1),x)
        with self.assertRaises(ValueError):forecast(None)
