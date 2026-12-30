import unittest
import numpy as np
from refinement import ranges,tail,refine,length,parts,read,prefix_bound
from portable_masks import unpack
from rounding_margin import radius
from personal_quiet import tangent,load_cov
from power_state import features,powers
from rest_mdm import normalize


class TestRefinement(unittest.TestCase):
    def test_all_cells(self):
        h=np.arange(65536,dtype=np.uint16).view(np.float16)
        h=h[np.isfinite(h)]
        self.assertEqual(len(h),63488)
        L,U=ranges(h)
        self.assertTrue((U>=L).all())
        np.testing.assert_array_equal(U[:31743],L[1:31744])
        np.testing.assert_array_equal(L[:31744],L[31744:])
        np.testing.assert_array_equal(U[:31744],U[31744:])
        self.assertEqual(L[0],0)
        self.assertEqual(U[31743].astype(np.uint32).view(np.float32),65520.)
        # Endpoint and interior codes. Decode signed zeros exactly.
        rnd=np.random.default_rng(712)
        for values in (L,U,rnd.integers(L,U+1),((U+L)//2)):
            fp=np.copysign(values.astype(np.uint32).view(np.float32),h).astype(np.float32)
            for j in range(0,len(h),63):
                x=h[j:j+63];y=fp[j:j+63]
                back=refine(x,tail(x,y))
                np.testing.assert_array_equal(y.view(np.uint32),back.view(np.uint32))
        # Source values just inside the two cell edges. Include direct
        # roundings for which the wider result may itself land on a tie.
        ll=L.astype(np.uint32).view(np.float32).astype(float)
        uu=U.astype(np.uint32).view(np.float32).astype(float)
        for z in (np.nextafter(ll,uu),np.nextafter(uu,ll)):
            raw=np.copysign(z,h)
            np.testing.assert_array_equal(raw.astype(np.float16).view(np.uint16),h.view(np.uint16))
            y=raw.astype(np.float32)
            for j in range(0,len(h),37):
                x=h[j:j+37];a=y[j:j+37]
                np.testing.assert_array_equal(a.view(np.uint32),refine(x,tail(x,a)).view(np.uint32))

    def test_ordinary(self):
        gen=np.random.default_rng(711)
        for z in (gen.normal(size=25),np.array([-0.,0.,1e-120]),np.array([8e11,11.])):
            for mode in ('cell','full','prefix'):
                x,t=parts(z,mode);b=read(x,t)
                np.testing.assert_array_equal(b.view(np.uint32),z.astype(np.float32).view(np.uint32))
                if mode=='prefix':
                    c=read(x)
                    self.assertTrue((abs(z-c.astype(float))<=65537.*radius(c)).all())
        self.assertEqual(parts(np.zeros(8))[0][:1],b'F')
        self.assertEqual(parts(np.ones(8))[0][:1],b'H')

    def test_refuse(self):
        h=np.ones(7,dtype=np.float16)
        for val in (np.zeros(7,dtype=np.float32),-h.astype(np.float32),h):
            with self.assertRaises(ValueError):tail(h,val)
        with self.assertRaises(ValueError):ranges(h*np.float16(np.inf))
        with self.assertRaises(ValueError):parts(np.full(5,np.nan))
        total,size=length(*ranges(h))
        for b in (bytes(size-1),bytes(size+1),total.to_bytes(size,'big')):
            with self.assertRaises(ValueError):refine(h,b)
        first,last=parts(h.astype(float))
        for x,y in [(first,b'R'),(first,last+b'1'),(first[:-1],last),(first,b'L'+last[1:]),(b'F',None)]:
            with self.assertRaises(ValueError):read(x,y)

    def test_prefix_corners(self):
        rng=np.random.default_rng(751)
        d=6;tags=tuple('ABCDEFG')
        x=rng.normal(size=(10,d,30));x=normalize(x@x.swapaxes(1,2))
        for k in ('tangent','csp'):
            z=rng.normal(size=(d,d))
            h=np.eye(d)+z@z.T
            u=np.r_[h[np.triu_indices(d)],rng.normal(size=22)]if k=='tangent'else rng.normal(size=29)
            a=read(parts(u,'prefix')[0]);w=65537*radius(a)
            s,b,ok=prefix_bound(k,a,x,tags)
            for sign in rng.choice([-1.,1.],(20,len(u))):
                p,q,r=unpack(k,d,a.astype(float)+sign*w)
                val=(features(powers(x,p))if k=='csp'else tangent(load_cov(x),p))@q+r
                self.assertTrue((abs(s-val)<=b).all())
                self.assertTrue(((s[ok]>0)==(val[ok]>0)).all())


if __name__=='__main__':unittest.main()
