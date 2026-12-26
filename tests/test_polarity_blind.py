import sys,unittest
from pathlib import Path
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/d)for d in ('src','audit')]
from polarity_blind import fit_sign,subsets
from polarity_test import aucodes
class Checks(unittest.TestCase):
    def test_sign(self):
        rng=np.random.default_rng(300)
        for r in (3,5,9):
            x=rng.normal(size=(2,r,9,6))
            a=fit_sign(x,r<9)
            b=fit_sign(-x,r<9)
            for name in a:self.assertAlmostEqual(a[name],-b[name],places=9)
            fixed=np.eye(6)[np.arange(9)%6]
            q=fit_sign(fixed[None,None]+x*.01,r<9)
            self.assertTrue(all(v>0 for v in q.values()))
    def test_time(self):
        t=np.arange(9)[None,None,:]*1000+np.zeros((2,3,1))
        a=subsets([t],[0,0],850)
        self.assertEqual(list(a['5'][0]),[0,2,4,6,8])
        t[0,1,0]=2001
        self.assertFalse(len(subsets([t],[0,0],850)['5'][0]))
    def test_axis(self):
        a=np.arange(24).reshape(2,3,4)
        x=aucodes(a,[2,1],np.array([[1,2],[3,2]]))
        self.assertEqual(x.tolist(),[[9,7],[22,18]])
if __name__=='__main__':unittest.main()
