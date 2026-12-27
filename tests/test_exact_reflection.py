from fractions import Fraction
import unittest
import numpy as np
from exact_reflection import exact
from paired_waveform import reflect


class ExactTests(unittest.TestCase):
    def test_rational(self):
        rng=np.random.default_rng(477)
        for r in [1,2,5,10,64]:
            c=rng.permutation(np.repeat([0,6],r))
            z=rng.normal(size=(len(c),11,2))*np.exp2(rng.integers(-33,39,size=(len(c),11,2)))
            z[:,2]=z[:,1]
            z[0,4,1]=np.nextafter(z[0,3,1],np.inf)
            g,f,y,count=exact(z,c)
            np.testing.assert_array_equal(y,z)
            self.assertGreater(count,1)
            for j in [0,6]:
                u=z[c==j]
                # Evaluate the linear map with exact rationals, including ties.
                h=np.vectorize(Fraction,otypes=[object])(u)
                v=2*h.sum(0,keepdims=True)/r-h
                np.testing.assert_array_equal(v[:,1:]>v[:,:-1],g[c==j])
                np.testing.assert_allclose(v.astype(float),f[c==j],rtol=1.e-12,atol=1.e-15)

    def test_zeros(self):
        u=np.zeros((5,4,1))
        g,f,y,n=exact(u,[1]*5)
        self.assertFalse(g.any())
        np.testing.assert_equal(f,u)
        np.testing.assert_equal(u,y)
        self.assertEqual(n,0)

    def test_comparison(self):
        rng=np.random.default_rng(9)
        u=rng.normal(size=(60,5,16))
        c=np.tile(np.arange(12),5)
        g,f,y,n=exact(u,c)
        np.testing.assert_allclose(reflect(u,c),f,atol=1.e-14)
        np.testing.assert_array_equal(g,f[:,1:]>f[:,:-1])
        with self.assertRaises(ValueError):exact(u,c[:-1])
        with self.assertRaises(ValueError):exact(u,np.r_[c[:-1],1])
        with self.assertRaises(ValueError):exact(u*np.inf,c)


if __name__=='__main__':unittest.main()
