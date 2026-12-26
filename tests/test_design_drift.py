import sys,unittest
from pathlib import Path
from itertools import product
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from design_estimability import dimension,example
from design_checks import one
from drift_moment import drift_fifth,mass
from gain_orientation import residual,fifth,polar

class Drift(unittest.TestCase):
    def test_design(self):
        for i in [2,3,4,5]:
            p=i-1
            w=dimension(one(p),3)
            self.assertEqual(w['gap'],(i-1)*(i-2)//2)
        a,b=example([[1,0],[0,1],[1,1]],3)
        self.assertEqual(len(a),3)
    def test_profiles(self):
        rng=np.random.default_rng(12219)
        for t in [3,4,7]:
            for r in [3,4,5]:
                x=rng.normal(size=(5,t,4))
                v=np.repeat(x[:,None],r,axis=1)
                u=rng.normal(size=(5,r,1,4))
                for m,w in enumerate(mass(t,r)):
                    if w>0:np.testing.assert_allclose(drift_fifth(v+u,m),fifth(residual(x)),atol=2.e-13)
                    else:self.assertRaises(ValueError,drift_fifth,v,m)
                if not mass(t,r).sum():self.assertRaises(ValueError,drift_fifth,v)
    def test_agreement(self):
        rng=np.random.default_rng(3107)
        x=rng.normal(size=(7,5,9,4))
        np.testing.assert_allclose(drift_fifth(x,0),polar(residual(x),5),atol=3.e-13)
        y=drift_fifth(x)
        v=x+100*rng.normal(size=(7,5,1,4))+50*rng.normal(size=(7,5,9,1))
        np.testing.assert_allclose(y,drift_fifth(v),atol=1.e-12)
        np.testing.assert_allclose(y,drift_fifth(-x[:,::-1,::-1,::-1])*(-1),atol=1.e-12)
    def test_skew(self):
        rng=np.random.default_rng(303)
        # 2^12 atoms of a heterogeneous skewed, within-cell dependent law.
        t,k,r=4,4,3
        z=rng.normal(size=(t,k))
        v=rng.normal(size=(r,t,k))
        d=rng.normal(size=(r,1,k))
        e=np.array(list(product((-1.,2.),repeat=t*r))).reshape(-1,r,t,1)
        p=np.where(e>0,1/3,2/3).prod(axis=(1,2,3))
        q=np.concatenate([drift_fifth(z+h*v+d)for h in np.split(e,32)])
        self.assertAlmostEqual(p@q,fifth(residual(z)),places=11)
if __name__=='__main__':unittest.main()
