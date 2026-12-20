from unittest import TestCase
import numpy as np
from assignment_spectrum import ranks,spectrum
from detection_limits import mde

class SpectralRank(TestCase):
    def test_rank_all_pairs(self):
        r=np.random.default_rng(217)
        x=r.normal(size=(8,3,5));w=r.integers(-1,2,8)
        a,n,j=ranks(w,x)
        y=sum(np.sign((w[i]-w[h])*(x[i]-x[h])) for i in range(len(w)) for h in range(i))
        np.testing.assert_array_equal(a,y)
        self.assertEqual((n,j),(28,(w[:,None]!=w).sum()//2))
    def test_location(self):
        for n in (200,800):
            for k,f in enumerate([6.25,12.5,23.75,40,80]):
                x=np.sin(2*np.pi*f*np.arange(n)*.8/n)
                self.assertEqual(spectrum(x).argmax(),k)
    def test_sensitivity(self):
        self.assertAlmostEqual(mde(25,.8,.05),.58402,places=3)
        self.assertGreater(mde(25,.9,.005),mde(25,.8,.05))
    def test_adaptive_quadrature(self):
        from scipy.integrate import quad
        from scipy.stats import chi2,t
        from scipy.special import ndtr
        for n,a in [(12,.005),(25,.05/7),(41,.005)]:
            d=mde(n,.8,a)
            crit=t.isf(a/2,n-1)
            def prob(x):
                v=crit*np.sqrt(x/(n-1))
                return (ndtr(d*np.sqrt(n)-v)+ndtr(-d*np.sqrt(n)-v))*chi2.pdf(x,n-1)
            self.assertAlmostEqual(quad(prob,0,np.inf)[0],.8,places=8)
