import unittest
import numpy as np
from feedback_audit import prefixes,certify,syntax


class VerifyCriteria(unittest.TestCase):
    def setUp(self):
        self.p=np.array([[500,500],[640,360],[690,310],[710,290],
                         [500,500],[490,510],[340,660],[510,490],[420,580]])*1000
        self.n=[4,3,2]
        self.theta=[600000,700000]
        self.y=[0,0,1]
        self.h=[1,0,0]
        self.hit=[0,1]
        self.bad=[0,1]

    def test_informative(self):
        self.assertEqual(prefixes(self.p,self.n,self.theta),('cross',))
        r,s=certify(self.p,self.n,self.theta,self.y,self.h,self.hit,self.bad)
        self.assertFalse(r.complete)
        self.assertTrue(s.strict)
        self.assertEqual(s.choice,(0,1,-1))
        self.assertEqual(s.wrong,(1,0))
        self.assertEqual(s.timeouts,(0,1))

    def test_ambiguous_or_inconsistent(self):
        p=np.array([[500000,500000],[500000,500000]])
        a=certify(p,[2],self.theta,[0],[0],[0,0],[0,0])
        self.assertTrue(all(v.complete for v in a))
        b=certify(p,[2],self.theta,[0],[1],[0,0],[0,0])
        self.assertFalse(any(v.complete for v in b))
        self.assertEqual(prefixes(p,[2],self.theta),('same','cross'))

    def test_rounding(self):
        z=np.array([[650000,350000]])
        a=certify(z,[1],[650000,660000],[0],[1],[1,0],[0,0])[0]
        self.assertTrue(a.complete)
        self.assertFalse(a.strict)
        self.assertEqual(a.exact_boundary,1)
        b=certify(z,[1],[649999,660000],[0],[1],[1,0],[0,0])[0]
        self.assertTrue(b.complete)
        self.assertFalse(b.strict)
        self.assertEqual(b.exact_boundary,0)

    def test_support(self):
        self.assertEqual(syntax(['lh_wronghits','RH_wrongHits']),'cross')
        self.assertEqual(syntax(['lh_threhsold_wronghits','rh_threhsold_wronghits']),'same')
        self.assertIsNone(syntax(['lh_wronghits','rh_threhsold_wronghits']))
        with self.assertRaises(ValueError):prefixes(self.p,self.n,[.1,.2])
        with self.assertRaises(ValueError):prefixes(self.p,self.n[:-1],self.theta)
        with self.assertRaises(ValueError):prefixes(self.p*0,self.n,self.theta)
        with self.assertRaises(ValueError):certify(self.p,self.n,self.theta,self.y,self.h,[5,0],self.bad)


if __name__=='__main__':unittest.main()
