import unittest
from solitary import exposed,union
from solitary_eval import verify

class SingleMismatch(unittest.TestCase):
    def test_unfilled(self):
        x=[(2,2),(3,2),(2,2),(1,1)]
        self.assertEqual(exposed(x,1,10,3),5)
        self.assertEqual(exposed(x,1,8,3),13)
        self.assertEqual(exposed(x,1,14,0),0)
        for L in range(2,15):verify(x,1,L,[0,2,3],True)
    def test_exhaustion(self):
        x=[(99,99)]*18;x[8]=(100,98)
        self.assertEqual(union(x,8,750,range(18)),254)
        self.assertEqual(exposed(x,8,750,15),0)
        for v in range(7):self.assertEqual(exposed(x,8,750,v+8),1<<(v+1))
    def test_spanning_multiple_pairs(self):
        x=[(1,1),(1,1),(2,2),(1,8),(1,1)]
        self.assertEqual(exposed(x,3,5,3),7)
        for L in range(2,13):verify(x,3,L,range(5),True)
        with self.assertRaises(ValueError):exposed(x,1,5,3)
