import unittest
from repeated_matching import *
class Repeated(unittest.TestCase):
    def test_global(self):
        rng=np.random.default_rng(269)
        for m,k in [(2,2),(2,3),(3,2)]:
            for rep in range(8):
                a=np.array(list(permutations(range(m*k))))
                z=a[rng.integers(len(a))]
                f=Filter(m,k)
                for i in rng.permutation(m*k*2):
                    self.assertEqual(f.count(),len(a))
                    s=i%(m*k);r=z[s]//k;d=z[s]%k
                    for j in range(m*k):
                        p=np.bincount(a[:,j],minlength=m*k)/len(a)
                        np.testing.assert_allclose(p,f.forecast(j).ravel(),atol=1.e-15)
                    mask=int(rng.integers(1<<k))|(1<<int(d))
                    f.observe(s,r,mask)
                    a=a[(a[:,s]//k==r)&((mask>>(a[:,s]%k))&1==1)]
                self.assertEqual(f.count(),len(a))
    def test_cycles(self):
        for k in range(2,6):
            f=Filter(1,k)
            for i in range(k-1):f.observe(i,0,1<<i)
            self.assertEqual(f.count(),1)
            self.assertEqual(f.forecast(k-1)[0,k-1],1.)
            with self.assertRaises(ValueError):f.observe(k-1,0,1)
            self.assertEqual(f.count(),1)
            h=Filter(1,k)
            for i in range(k):h.observe(i,0,(1<<i)|(1<<((i+1)%k)))
            self.assertEqual(h.count(),2)
    def test_sign(self):
        self.assertEqual(response(3,-1,True),14)
        self.assertEqual(response(3,1,True),1)
        self.assertEqual(response(4,0,False),15)
        f=Filter();f.observe(0,1,15)
        with self.assertRaises(ValueError):f.observe(0,0,3)
        np.testing.assert_allclose(f.forecast(0).sum(0),.25)
        np.testing.assert_allclose(f.forecast(1).sum(0),.25)
