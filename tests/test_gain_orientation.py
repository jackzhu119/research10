from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from gain_orientation import *

class GainTests(unittest.TestCase):
    def test_formula(self):
        rng=np.random.default_rng(2994)
        for n,k in [(3,3),(5,8),(12,3),(15,9)]:
            for _ in range(8):
                y=rng.integers(0,k,size=n);a=rng.uniform(.01,6,size=n)
                x=np.eye(k)[y]*a[:,None];m=mass(y,a,k)
                z=residual(x+rng.normal(size=(1,k))+rng.normal(size=(n,1)))
                self.assertAlmostEqual(fifth(z),m,places=8)
                self.assertAlmostEqual(witness(-2*x),-32*m,places=8)
                p=sum(triple(z[list(i)])for i in combinations(range(n),3))/(162*n**3)
                self.assertAlmostEqual(p,m,places=8)
                w=residual(np.eye(k)[y])
                self.assertAlmostEqual(fifth(w),cubic(w))
    def test_general_panel(self):
        rng=np.random.default_rng(2996)
        x=residual(rng.normal(size=(140,10,7)))
        y=sum(triple(x[:,list(i)])for i in combinations(range(10),3))/(162*10**3)
        np.testing.assert_allclose(y,fifth(x),atol=2.e-12)
        z=np.repeat(x[:,None],5,axis=1)
        np.testing.assert_allclose(polar(z),y,atol=1.e-11)
        np.testing.assert_allclose(polar(z[:,:3],3),cubic(x),atol=1.e-12)
        z=rng.normal(size=(40,5,12,9))
        np.testing.assert_allclose(polar(z),polar(z[:,::-1]),atol=1.e-12)
        v=z.copy();v[:,1]*=-4
        np.testing.assert_allclose(polar(v),-4*polar(z),atol=1.e-11)
    def test_examples(self):
        h=np.eye(3)[[0,0,1]]
        for g in [(1.,1.,3.),(.1,.1,.7)]:
            z=residual(h*np.array(g)[:,None]);self.assertAlmostEqual(fifth(z),0.)
            self.assertGreater(abs(cubic(z)),1.e-4)
        z=residual(h*np.array([1.,1.3,.7])[:,None])
        self.assertLess(cubic(z),0.)
        self.assertGreater(fifth(z),0.)
if __name__=='__main__':unittest.main()
