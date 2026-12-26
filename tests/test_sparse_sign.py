import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from sparse_sign import *
from sparse_exact import exact
class SparseSigns(unittest.TestCase):
    def test_invariance(self):
        rng=np.random.default_rng(621)
        for s in (1,2,4):
            k=2*s+1
            q=rng.uniform(size=(40,9,k))
            v=np.argsort(q,axis=-1)
            np.put_along_axis(q,v[:,:,s:],0,axis=2)
            x=q+rng.normal(size=(40,9,1))+rng.normal(size=(40,1,k))
            a=fit(x,s)
            np.testing.assert_allclose(a.fitted(),x,atol=1.e-12)
            np.testing.assert_allclose(contrast(x,s),margin(q,s)/2,atol=1.e-12)
            np.testing.assert_allclose(contrast(-x,s),-contrast(x,s),atol=1.e-12)
    def test_distance(self):
        rng=np.random.default_rng(111)
        x=rng.normal(size=(42,4,3))
        a=fit(x)
        y=exact(x)
        self.assertTrue((y<=a.distance+1.e-11).all())
        self.assertTrue((a.distance<=2.5*y+1.e-11).all())
        self.assertTrue((np.max(abs(x-a.fitted()),(1,2))<=a.distance+1.e-11).all())
        with self.assertRaises(ValueError):fit(x,2)
if __name__=='__main__':unittest.main()
