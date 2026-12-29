import unittest
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from scipy.linalg import helmert
import bipolar_centroid as bp


class PairVariance(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(611)
        self.x=rng.standard_normal((44,7,128))
        self.x[:,3]*=1.8
        self.y=np.arange(44)%2;self.g=np.arange(44)%7
        self.z=bp.signals(self.x)
        self.names='A B C D E F G'.split()
        self.model=bp.Centroids(self.names,bp.train(self.z,self.y,self.g)[None])

    def test_physical_and_inverse(self):
        a=self.x;h=helmert(7)
        v=h@bp.center(a);c=v@v.swapaxes(1,2)
        np.testing.assert_allclose(bp.covariances(c),self.z,atol=2.e-14)
        tr=c.trace(axis1=1,axis2=2)
        np.testing.assert_allclose(bp.invert(self.z,7),(h.T@c@h)/tr[:,None,None],atol=2.e-14)
        scales=np.linspace(.02,99,len(a))[:,None,None]
        np.testing.assert_allclose(bp.signals((a+a[:,1:2]**2)*scales),self.z,atol=2.e-14)

    def test_all_masks_and_reordering(self):
        for n in range(3,8):
            for mask in combinations(range(7),n):
                ix=list(reversed(mask))
                names=[self.names[i]for i in ix]
                x=self.x[:,ix]
                z=bp.signals(x)
                np.testing.assert_allclose(bp.restrict(self.z,self.names,names),z,atol=2.e-14)
                direct=bp.train(z,self.y,self.g)
                short=self.model.retain(names)
                np.testing.assert_allclose(short.prototypes[0],direct,atol=2.e-14)
                base=np.mean((z-direct[0])**2-(z-direct[1])**2,1)
                np.testing.assert_allclose(short.raw(z)[0],base,atol=1.e-14)
                np.testing.assert_allclose(self.model.predict(x[20:],names,x[:20]),base[20:]-base[:20].sum()/52,atol=1.e-14)
                if 0 not in ix:
                    other=self.x.copy()
                    other[:,0,:]=np.nan
                    np.testing.assert_array_equal(bp.signals(other[:,ix]),z)

    def test_guards_and_disk(self):
        with self.assertRaises(ValueError):self.model.retain(['A','B'])
        with self.assertRaises(ValueError):self.model.retain(['A','A','B'])
        with self.assertRaises(ValueError):self.model.retain(['A','B','X'])
        with self.assertRaises(ValueError):self.model.predict(self.x,self.names[:6])
        with self.assertRaises(ValueError):bp.signals(np.zeros_like(self.x))
        with self.assertRaises(ValueError):self.model.margin(self.z,self.z)
        with TemporaryDirectory()as tmp:
            f=Path(tmp)/'edge.npz';self.model.save(f)
            copy=bp.Centroids.load(f)
            np.testing.assert_allclose(copy.margin(self.z),self.model.margin(self.z),atol=1.e-15)
            with self.assertRaises(FileExistsError):self.model.save(f)


if __name__=='__main__':unittest.main()
