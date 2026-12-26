from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from choice_support import *

class ChoiceSupport(unittest.TestCase):
    def test_exact(self):
        rng=np.random.default_rng(333)
        for i in range(120):
            k=rng.integers(2,15)
            y=rng.integers(0,k,size=rng.integers(3,40))
            p=np.bincount(y,minlength=k)
            z=template(y,k)
            t=support(p)
            b=template(collapse(p)[y],k)
            self.assertAlmostEqual((z*z).sum()/len(y),t.second)
            self.assertAlmostEqual((z**3).sum()/len(y),t.third)
            self.assertAlmostEqual(((z+b)**2).sum()/len(y),t.fixed_distance2)
            self.assertAlmostEqual(((z+b*t.best_scale)**2).sum()/len(y),t.free_distance2)
            self.assertEqual(t.free_distance2>0,len(set(y))>=3)
            if len(set(y))==2:np.testing.assert_allclose(z,-b,atol=1.e-14)
    def test_interactions(self):
        rng=np.random.default_rng(1381)
        x=rng.normal(size=(22,7,9))
        v=products(x)
        y=x+rng.normal(size=(22,1,9))+rng.normal(size=(1,7,9))
        q=products(y)
        for k in v:self.assertAlmostEqual(v[k],q[k])
        z=centered(x)
        for k in [2,3]:
            d=[np.prod(z[:,:,ix],axis=-1).sum()/22 for ix in combinations(range(9),k)]
            self.assertAlmostEqual(np.mean(d),v[f'cross{k}'])
    def test_boundary(self):
        q=support([1.e14,2,1])
        self.assertGreater(q.third,0.)
        self.assertGreater(q.free_distance2,0.)
        self.assertLess((gain_counterexample()[1]**3).sum(),0)
if __name__=='__main__':unittest.main()
