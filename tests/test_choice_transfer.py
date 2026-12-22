import unittest
import numpy as np
from choice_transfer import terms,prior,match,normalize,exact_cases
from translation import center_prefix

class TestChoiceTransfer(unittest.TestCase):
    def test_prefix(self):
        rng=np.random.default_rng(179)
        for k in (2,3,4,5):
            r=rng.normal(size=(7*k,k));G=np.eye(k)
            a,b,h=prior(r,G,.41)
            p,q=center_prefix(.41*r,.41*G,'previous')
            np.testing.assert_allclose(normalize(a-b),p,atol=1e-12)
            np.testing.assert_allclose(normalize(a-b+h),q,atol=1e-12)
            r[k+1:]+=rng.normal(size=r[k+1:].shape)
            u,v,w=prior(r,G,.41)
            np.testing.assert_array_equal(w[:k+2],h[:k+2])
    def test_donor(self):
        y=np.tile(np.arange(4),4)
        r=np.tile(np.eye(4),(4,1))
        a,b,h=prior(r,np.eye(4),.5)
        z,_=terms(y,a-b,h)
        for v in [False,True]:
            w=match(y,a,b,h,v)
            np.testing.assert_allclose(w[:-4],z['interaction'][:-4],atol=1e-14)
            self.assertTrue(np.isnan(w[-4:]).all())
    def test_exact(self):
        a,b=exact_cases(3)
        self.assertLess(a['choice'],0)
        self.assertGreater(b['choice'],0)
