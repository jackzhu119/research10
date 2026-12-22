import unittest
from reference_transfer import maps,frames,kernel,scores
import numpy as np
class References(unittest.TestCase):
    def test_fir(self):
        rng=np.random.default_rng(264)
        for fs in (128,160,500):
            n=fs//2
            x=rng.normal(size=(2,31*n))
            g,p,m,G=maps(fs)
            c,y,z,j=frames(x,fs)
            self.assertAlmostEqual(kernel(fs).sum(),0.,places=11)
            for a in range(2):
                t=np.convolve(x[a],kernel(fs),mode='same')
                u=np.stack([t[i*n:(i+1)*n]for i in range(2,30,5)])[j]
                np.testing.assert_allclose(u@g.F.T/np.sqrt(n),z[a],atol=1.e-11)
                h=np.pad(c[a],[(0,0),(2*n,2*n)],mode='reflect')
                np.testing.assert_allclose(h@g.B.T,c[a]@m['reflection'].T,atol=1.e-11)
    def test_constant(self):
        x=np.full((1,2240),657.599)
        q=scores(x,160,['A'])
        self.assertTrue((q.used==0).all() and q.risk.isna().all())
