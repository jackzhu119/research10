import sys,unittest
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/k)for k in ('src','audit')]
from types import SimpleNamespace
import numpy as np
from spell_blind import project,proportions,latent
from spell_blind_test import decision
class BlindTests(unittest.TestCase):
    def test_shift(self):
        rng=np.random.default_rng(444)
        units=rng.normal(size=(6,22,5))
        tags=np.array(list('abcdef'))
        book={k:SimpleNamespace(size=rng.integers(3,6,22))for k in tags}
        s=np.stack([book[k].size for k in tags])
        v=rng.normal(size=(6,6,5))[np.arange(6)[:,None],s]
        shifted=units+v
        np.testing.assert_allclose(project(units,tags,book),project(shifted,tags,book),atol=1.e-13)
        g=np.where(s==3,21,22)
        a,e=proportions(units,g)
        units[g==21]-=e;units[g==22]+=e
        q,f=proportions(units,g)
        np.testing.assert_allclose(q,-a)
    def test_gaussian(self):
        rng=np.random.default_rng(515)
        n=80;k=6;U=np.eye(k)-1/k;C=np.eye(4)
        h=np.array([1.2,-.6,-.7,3.])
        y=rng.integers(0,k,size=n)
        X=U[:,y].T[:,:,None]*h+.04*rng.normal(size=(n,k,4))
        v,r=latent(U.T@X,np.tile(np.sum(U*U,axis=0),(n,1)),C,-h)
        self.assertLess(r['plus'],r['minus'])
        self.assertGreater(h@v/(np.linalg.norm(h)*np.linalg.norm(v)),.99)
        self.assertEqual(decision(U.T@X@v,y)['hit'].mean(),1.)
        np.testing.assert_allclose(decision(np.zeros((n,k)),y)['hit'],1/k)
if __name__=='__main__':unittest.main()
