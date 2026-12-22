import unittest
import numpy as np
from rank_evidence import midrank,two_cells,log_average
from design_evidence import local

class RankTests(unittest.TestCase):
    def test_ties(self):
        z=[1,1,5,4,1]
        s=midrank(z,np.zeros(len(z)))
        np.testing.assert_allclose(s,[.5,.5,5/6,2.5/4,1.5/5])
        self.assertEqual(log_average([0.,0.]),0)
        self.assertAlmostEqual(np.exp(log_average([-1.,1.])),2/3)
    def test_envelope(self):
        rng=np.random.default_rng(197)
        for m in [2,5,20,40]:
            y=rng.permutation(np.repeat([0,1],m))
            z=rng.integers(-6,7,size=len(y))
            a=two_cells(y,z,m,full=True)
            b=two_cells(y,z**3+101*(np.arange(len(y))%2),m)
            np.testing.assert_array_equal(a['minimum'],b['minimum'])
            h,d,i,r,lo,hi=local(y,2*a['rank']-1,m)
            for t in range(1,len(y)+1):
                ks=np.arange(lo[t-1],hi[t-1]+1)[:,None]
                grid=log_average((h[:t]-(ks-i[:t])/r[:t])*d[:t])
                self.assertAlmostEqual(a['minimum'][t-1],min(grid))
                if t in [1,m,len(y)-1]:
                    s=two_cells(y[:t],z[:t],m)
                    np.testing.assert_allclose(s['minimum'],a['minimum'][:t],atol=1.e-12)
            self.assertTrue(np.all(two_cells(y,np.ones(2*m),m)['minimum']==0))
    def test_integral(self):
        # Uniform integral from an independent polynomial interpolation.
        x=np.random.default_rng(23).uniform(-1,1,(24,10))
        for j,z in enumerate(x):
            p=np.polynomial.Polynomial([1.])
            for w in z:p*=np.polynomial.Polynomial([1.,w])
            self.assertAlmostEqual(np.exp(log_average(z)),p.integ()(1))
