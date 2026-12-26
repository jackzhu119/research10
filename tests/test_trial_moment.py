import sys,unittest
from pathlib import Path
from itertools import product,permutations
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from trial_moment import trial_cubic,trial_fifth
from gain_orientation import cubic,fifth,polar,residual
from harmonic_check import all_cubic

class TrialKernel(unittest.TestCase):
    def test_raw(self):
        rng=np.random.default_rng(17)
        for x in [rng.normal(size=(2,6,10,5)),rng.normal(size=(3,2,9,4,11))]:
            for f,h in [(trial_fifth,fifth),(trial_cubic,cubic)]:
                np.testing.assert_allclose(f(x,'raw'),h(residual(x.mean(-3))),atol=3.e-13)
                np.testing.assert_allclose(f(x),f(np.flip(x,-1)[:,:,::-1]),atol=3.e-13)
    def test_coeff(self):
        for t,k in [(3,3),(4,6),(7,5),(5,4)]:
            for a,c in [(2.,3.),(-2.,7.),(0.,0.),(-1.,1.)]:
                x=np.zeros((t,k));x[0,1]=a;x[1,2]=c
                self.assertAlmostEqual(fifth(residual(x)),(t-2)*(k-2)/(k*t**3)*a*a*c*c*(a+c),places=11)
    def test_laws(self):
        rng=np.random.default_rng(71)
        z=rng.normal(size=(3,4))
        for n,law in [(3,'independent'),(2,'pair'),(3,'harmonic')]:
            e=rng.normal(size=(n,3,4))
            signs=np.array(list(product([2.,-1.]if law=='independent'else [1.,-1.],repeat=n*3))).reshape(-1,n,3,1)
            p=np.prod(np.where(signs>0,1/3,2/3),axis=(1,2,3))if law=='independent'else np.ones(len(signs))/len(signs)
            for f,h in [(trial_fifth,fifth),(trial_cubic,cubic)]:
                self.assertAlmostEqual(p@f(z+e*signs,law),h(residual(z)),places=11)
    def test_permutations(self):
        x=np.random.default_rng(32).normal(size=(5,3,4))
        G=list(permutations(range(5)))
        a=np.asarray(G)
        # The global permutation fixes row one; average the other two independently.
        y=np.empty((len(G),len(G),5,3,4))
        y[...,0,:]=x[:,0];y[...,1,:]=x[a,1][:,None];y[...,2,:]=x[a,2][None]
        self.assertAlmostEqual(polar(residual(y),5).mean(),trial_fifth(x),places=12)
        self.assertAlmostEqual(all_cubic(residual(y)).mean(),trial_cubic(x),places=12)
    def test_unknown_mean(self):
        a=np.random.default_rng(67).normal(size=(8,4,3,3))
        self.assertRaises(ValueError,trial_fifth,a[:,:2])
        self.assertRaises(ValueError,trial_fifth,a,'pair')
        self.assertRaises(ValueError,trial_fifth,a[:,:,:2])
if __name__=='__main__':unittest.main()
