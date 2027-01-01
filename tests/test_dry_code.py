import numpy as np
import unittest
from dry_code import bands,fit,scores


class Dry(unittest.TestCase):
    def test_electrode_clock_sign_and_suffix_independence(self):
        rng=np.random.default_rng(772);u=rng.normal(size=(4,630))
        y=np.arange(32)
        for sign in [1,-1]:
            z=np.stack([np.roll(u,sign*20*a,axis=-1)for a in y])
            model=fit(z,y)
            self.assertEqual(sign,model[2])
            a=np.repeat(z[:6],3,axis=0);g=np.repeat(np.arange(6),3)
            q=scores(a,g,model)
            np.testing.assert_array_equal(q.argmax(2),np.stack([g,g]))
            a[1:3]*=-23
            b=scores(a,g,model)
            np.testing.assert_allclose(q[:,0],b[:,0])
            np.testing.assert_allclose(q[:,3:],b[:,3:])
            with self.assertRaises(ValueError):fit(z[:30],y[:30])

    def test_truncation(self):
        q=np.arange(630)/600
        z=np.sin(2*np.pi*q*600/630*6)
        v=z+3+np.sin(2*np.pi*q*600/630*62)
        np.testing.assert_allclose(bands(v[None,None])[0,0],z,atol=2.e-13)
        with self.assertRaises(ValueError):bands(np.ones((1,3,600)))
