import unittest
from itertools import product
import numpy as np
from scipy.linalg import helmert
from personal_quiet import tangent,load_cov
from power_state import powers,features,Fitted
from rest_mdm import normalize,subset,measured
from portable_masks import MaskBank,as_names,layouts,width,pack,unpack
from rounding_margin import bank_score,certify,radius,change


def inputs(x):
    h=helmert(x.shape[1])
    a=h@(x-x.mean(-1,keepdims=True))
    return normalize(a@a.swapaxes(-1,-2))


def score(kind,coef,x):
    a,w,b=unpack(kind,x.shape[1],coef)
    t=tangent(load_cov(normalize(x)),a)if kind=='tangent'else features(powers(normalize(x),a))
    return t@w+b


class TestMaskBank(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(704)
        cls.raw=rng.normal(size=(60,9,92))
        cls.y=np.arange(30)%2
        cls.raw[:30,3,:]*=1.0+.45*cls.y[:,None]
        cls.sites=tuple('ABCDEFGHI')
        cls.keep=[tuple('ABCDEFGH'),tuple('ABCEFGI'),tuple('AEFGH')]
        cls.banks={k:MaskBank.fit(inputs(cls.raw[:30]),cls.y,cls.sites,cls.keep,k)
                   for k in ('tangent','csp')}

    def test_equivalent(self):
        for k,bank in self.banks.items():
            buf=bank.serialize()
            self.assertEqual(buf,MaskBank.restore(buf).serialize())
            self.assertEqual(bank.packed.size,sum(width(k,len(s)-1)for s in self.keep))
            for names in self.keep:
                obs=inputs(self.raw[:,[self.sites.index(s)for s in names]])
                ref=Fitted(obs[:30],self.y,obs[:20],k)
                np.testing.assert_allclose(bank.score(obs[30:],names),ref.score(obs[30:]),atol=1.e-11)
                np.testing.assert_allclose(bank.coefficients(names),pack(ref),atol=1.e-10)
                np.testing.assert_allclose(measured(inputs(self.raw),subset(self.sites,names)),obs,atol=1.e-14)

    def test_bad(self):
        b=self.banks['csp']
        for t in [self.keep[0][::-1],self.sites,tuple('AABDEF'),tuple('ADEFZ')]:
            with self.assertRaises(ValueError):b.coefficients(t)
        for y in [self.keep[:1]*2,[tuple('ABCDEZ')],[self.sites],[]]:
            with self.assertRaises(ValueError):layouts(self.sites,y)
        with self.assertRaises(ValueError):b.compact(np.float32).compact(np.float16)
        with self.assertRaises(ValueError):b.compact(np.int16)
        with self.assertRaises(ValueError):MaskBank(b.kind,b.sites,b.retained,b.packed[:-1])
        with self.assertRaises(ValueError):MaskBank(b.kind,b.sites,b.retained,np.zeros_like(b.packed))

    def test_spacing(self):
        # Enumerate the nonnegative finite binary16 grid.
        half=np.arange(0x7c00,dtype=np.uint16).view(np.float16)
        exact=half.astype('f8')
        expected=np.diff(np.r_[exact,65536.])/2
        np.testing.assert_array_equal(radius(half),expected)
        np.testing.assert_array_equal(radius(-half),expected)
        a=np.array([0.,2.**-149,1.,-2.,np.finfo('f4').max],np.float32)
        np.testing.assert_array_equal(radius(a),[2.**-150,2.**-150,2.**-24,2.**-23,2.**103])
        for v in [np.array([1]),np.array([1.]),np.array([np.inf],dtype='f2')]:
            with self.assertRaises(ValueError):radius(v)

    def test_bound(self):
        gen=np.random.default_rng(705)
        for k,dtype in product(('tangent','csp'),(np.float16,np.float32)):
            b=self.banks[k];u=MaskBank.restore(b.compact(dtype).serialize())
            self.assertTrue(np.all(np.abs(b.packed-u.packed.astype(float))<=radius(u.packed)))
            for names in self.keep:
                x=inputs(self.raw[30:,[self.sites.index(s)for s in names]])
                v=b.score(x,names);a,limit,ok=bank_score(u,x,names)
                np.testing.assert_array_equal(a,u.score(x,names))
                self.assertTrue(np.all(np.abs(a-v)<=limit))
                self.assertTrue(np.all((a[ok]>0)==(v[ok]>0)))
                self.assertTrue(ok.any())
                # Check other real coefficients in the conservative cells,
                # including corners that need not round into this grid point.
                pack0=u.coefficients(names)
                for i in range(6):
                    sep=gen.choice([-1.,1.],len(pack0))
                    projected=score(k,pack0.astype(float)+sep*radius(pack0),x)
                    self.assertTrue(np.all(np.abs(a-projected)<=limit))

    def test_rank_one_zero_and_tie(self):
        x=np.stack([np.diag([1.,0,0,0]),np.eye(4)/4])
        f=np.eye(4);f[0,1]=1.;f[:,0]=[1.e-10,1.,1.,1.]
        a=np.r_[f.ravel(),np.zeros(5)].astype(np.float32)
        s,b,stable=certify('csp',a,x,tuple('ABCDE'))
        self.assertTrue(np.isinf(b[0]))
        self.assertTrue(np.all(s==0)and not stable.any())
        self.assertTrue(np.isinf(change(1,1)))
        # Loaded tangent matrix is positive even for a rank-one scatter.
        p=np.r_[np.eye(4)[np.triu_indices(4)],np.zeros(10),1.].astype(np.float16)
        a,m,c=certify('tangent',p,x,tuple('ABCDE'))
        self.assertTrue(np.all(c))
        p[0]=1.e-5
        self.assertFalse(certify('tangent',p,x,tuple('ABCDE'))[2].any())


if __name__=='__main__':unittest.main()
