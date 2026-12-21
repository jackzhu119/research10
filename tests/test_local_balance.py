from local_balance import diagnose
import unittest

class Structure(unittest.TestCase):
    def test_prefix(self):
        for n in range(1,14):
            r=diagnose(([1,0]*10)[:n])
            self.assertEqual(r['complete'],1-n%2)
            self.assertEqual(r['perfect_prefix'],1)
            self.assertEqual(r['pairs'],n//2)
            self.assertEqual(r['offset'],(n-1)//2)
            self.assertEqual(r['peak'],1)
        self.assertEqual(diagnose([1,1,0,0])['bad'],2)
