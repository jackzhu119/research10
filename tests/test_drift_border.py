from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from drift_rank import system,rank
from drift_small import recipe,small
from gain_orientation import residual,fifth
class Border(unittest.TestCase):
    def test_ranks(self):
        a,b,*_=system(3,3,True,True)
        self.assertEqual((rank(a),rank(a.row_join(b))),(43,44))
    def test_border(self):
        self.assertTrue(len(recipe()))
        x=np.random.default_rng(47).normal(size=(8,3,5))
        np.testing.assert_allclose(small(np.repeat(x[:,None],3,axis=1)),fifth(residual(x)),atol=1.e-12)
if __name__=='__main__':unittest.main()
