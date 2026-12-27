import unittest
import numpy as np
from simultaneous import objects,cartesian,tie_integral,expected,empirical,panel_votes,opportunity
from pair_exclusion import overlap


class SimultaneousTests(unittest.TestCase):
    def test_code(self):
        cells=np.arange(36).reshape(6,6)
        z=np.stack([np.isin(cells,x).ravel()for x in np.vstack([cells,cells.T])])
        v,y=cartesian(np.tile(z,(4,1)),11)
        self.assertEqual(v.shape,(2,6,4))
        self.assertEqual(len(np.unique(v)),48)
        np.testing.assert_array_equal(np.sort(v[np.arange(2),y].ravel()),np.flatnonzero(np.tile(z[:,11],4)))
        with self.assertRaises(ValueError):cartesian(z[:-1],11)
        z[:,0]=z[:,1]
        with self.assertRaises(ValueError):cartesian(z,0)

    def test_credit(self):
        self.assertAlmostEqual(tie_integral(np.zeros(7),np.ones(7)),.125)
        self.assertAlmostEqual(tie_integral(np.array([1.,0.]),np.array([0.,.5])),.25)
        with self.assertRaises(ValueError):tie_integral(np.array([.2]),np.array([1.1]))

    def test_one_rotation(self):
        a=np.array([1,2,0,0,1,2,2,1,0])
        v,y=objects(a,0);G=overlap(np.arange(9),1);z=np.sin(np.arange(9))
        for h in (1,2,3):
            b=expected(v,y,h,G,z,1.)
            np.testing.assert_allclose(b,empirical(v,y,h,G,z,1.,draws=None))
            self.assertAlmostEqual(b[0],opportunity(v,y,h,G))
        mask=np.ones((1,9),bool)
        with self.assertRaises(ValueError):panel_votes(v[None],G,mask,z,1.)
        no=expected(v,y,1,G&False,z,1.)
        self.assertAlmostEqual(no[0],1/3)
        self.assertAlmostEqual(no[1],no[2])

    def test_two_axes(self):
        rng=np.random.default_rng(554)
        d=2;m=3;k=3;n=d*m*k
        y=np.array([0,1])
        for _ in range(7):
            v=rng.permutation(n).reshape(d,m,k)
            z=rng.integers(-1,2,n)
            g=overlap(np.arange(n),3)
            for h in (1,2,3):
                a=expected(v,y,h,g,z,.5)
                b=empirical(v,y,h,g,z,.5,draws=None)
                np.testing.assert_allclose(a,b,atol=1.e-13)
                self.assertAlmostEqual(a[0],opportunity(v,y,h,g))
                rev=rng.permutation(n)
                q=expected(np.argsort(rev)[v],y,h,g[rev][:,rev],z[rev],.5)
                np.testing.assert_allclose(q,a,atol=1.e-13)
