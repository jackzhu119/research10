import unittest
import numpy as np
from mi_four import fit,bands,covs,tangent

class TestMI(unittest.TestCase):
    def test_origin_and_no_future(self):
        r=np.random.default_rng(409)
        a=r.normal(size=(12,14,1050))
        s=bands(a,256,256)
        x=a.copy();x[:,:,896:]+=r.normal(size=x[:,:,896:].shape)*100
        t=bands(x,256,256)
        for k in t:np.testing.assert_array_equal(s[k],t[k])
        x=a.copy();x[:,:,256:]+=r.normal(size=x[:,:,256:].shape)*100
        np.testing.assert_array_equal(s['pre'],bands(x,256,256)['pre'])
    def test_offset_and_input(self):
        r=np.random.default_rng(410)
        v=r.normal(size=(50,14,400))*np.linspace(1.,2.,14)[None,:,None]
        a=covs(v)
        np.testing.assert_allclose(a,covs(v+r.normal(size=(50,1,400))),atol=1.e-12)
        y=np.tile(np.arange(4),10);m=fit(a[:40],y)
        pred=m.predict(a[40:]);np.testing.assert_allclose(pred[:3],m.predict(a[40:43]))
        z=fit(a[:40],(y+1)%4)
        np.testing.assert_allclose(pred,z.predict(a[40:])[:,[1,2,3,0]],atol=1.e-10)
        np.testing.assert_allclose(tangent(np.eye(3)[None],np.eye(3)),0,atol=1.e-14)
