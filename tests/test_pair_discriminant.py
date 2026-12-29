from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from pair_discriminant import Moments,signals,sufficient


class TestMoments(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(628)
        self.x=self.rng.normal(size=(72,6,56))
        self.y=np.tile([0,1],36);self.g=np.repeat(np.arange(4),18)
        self.a='ABCDEF';self.folds=[self.g!=k for k in range(4)]
        self.h=Moments.fit(list(self.a),signals(self.x),self.y,self.g,self.folds)

    def test_subsets(self):
        for v in [[4,5,2],[0,1,2,3],[4,1,5,0,3],[5,4,3,2,1,0]]:
            labs=[self.a[i] for i in v]
            a=self.x[:,v];z=signals(a)
            local=Moments.fit(labs,z,self.y,self.g,self.folds)
            new=self.h.retain(labs)
            np.testing.assert_allclose(new.raw(z),local.retain(labs).raw(z),atol=1e-11)
            np.testing.assert_allclose(new.predict(a),self.h.predict(a,labs),atol=1e-11)
            np.testing.assert_allclose(new.predict(a,a[:20]),new.raw(z).mean(0)-
                        new.raw(z[:20]).sum(1).mean()/52.,atol=1e-11)

    def test_training_is_person_weighted(self):
        a=signals(self.x)
        b=np.r_[np.arange(len(a)),np.flatnonzero((self.g==0)&(self.y==1))]
        v=sufficient(a,self.y,self.g);w=sufficient(a[b],self.y[b],self.g[b])
        for k in (0,1):np.testing.assert_allclose(v[k],w[k],atol=1.e-14)
        self.assertNotAlmostEqual(v[2],w[2])

    def test_common_reference_gain_permutation(self):
        v=self.x+self.rng.normal(size=(len(self.x),1,56))
        v*=np.exp(self.rng.normal(size=(len(v),1,1)))
        a=self.h.predict(self.x,list(self.a))
        b=self.h.predict(v[:,::-1],list(self.a[::-1]))
        np.testing.assert_allclose(a,b,atol=1.e-11)
        x=self.x.copy();x[:,2]=np.nan
        keep=[0,1,3,4,5];labs=[self.a[k]for k in keep]
        np.testing.assert_array_equal(self.h.predict(x[:,keep],labs),self.h.predict(self.x[:,keep],labs))
        with self.assertRaises(ValueError):self.h.predict(x,list(self.a))
        with self.assertRaises(ValueError):self.h.retain(['A','B','A'])
        with self.assertRaises(ValueError):self.h.retain(['A','D','G'])
        with self.assertRaises(ValueError):self.h.predict(self.x,list(self.a),self.x[:21])

    def test_io(self):
        with TemporaryDirectory()as tmp:
            p=Path(tmp)/'head.npz'
            self.h.save(p)
            h=Moments.load(p)
            np.testing.assert_array_equal(h.predict(self.x,list(self.a)),self.h.predict(self.x,list(self.a)))
            with self.assertRaises(FileExistsError):h.save(p)


if __name__=='__main__':unittest.main()
