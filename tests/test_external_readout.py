import unittest
from pathlib import Path
import sys
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'src'),str(root/'audit')]
from external_readout import Choice,fit
from marker_masks import neighborhood,scores,pmf
from donor_boundary import whiten,issued_means
from lag_remainder import energy,smooth


class TestControls(unittest.TestCase):
    def test_grid(self):
        for r,c in [(6,6),(9,8)]:
            a=neighborhood(r,c)
            self.assertEqual(len(np.unique(a,axis=0)),r*c)
            for j in range(r*c):
                b=np.eye(r*c,dtype=int)[~a[j]]
                p=pmf(scores(b,(r,c))['suppression'])
                self.assertEqual(p[j],1)
                for order in (b,b[::-1]):
                    self.assertEqual(scores(order,(r,c))['suppression'].max(),0)
            self.assertLess(scores(np.eye(r*c),(r,c))['suppression'].max(),0)

    def test_blind(self):
        rng=np.random.default_rng(4)
        def item(i):
            x=rng.normal(size=(16,7));y=i%4
            a=np.eye(4)[np.concatenate([rng.permutation(4) for _ in range(4)])]
            return Choice(0,0,i,x,x*.2,a,y)
        train=[item(i)for i in range(20)]
        test=[item(i)for i in range(7)]
        m,_=fit(train,test)
        for s in test:s.y=(s.y+1)%4
        n,_=fit(train,test)
        for k in m:np.testing.assert_allclose(m[k],n[k])

    def test_noise_identity(self):
        rng=np.random.default_rng(44)
        d=62;t=np.arange(40)*d
        self.assertAlmostEqual(energy(t,d,smooth(d)),0.)
        x=rng.normal(size=(40,400,31));ids=np.arange(40)%4
        x-=x.mean(-1,keepdims=True)
        a=issued_means(x,ids)
        ix=rng.permutation(len(x))
        np.testing.assert_allclose(a,issued_means(x[ix],ids[ix]),atol=1e-11)
        z,r=whiten(a)
        self.assertEqual(z.shape[-1],30)
        m=z.reshape(-1,30)
        np.testing.assert_allclose(m.T@m/len(m),np.eye(30),atol=1e-11)
