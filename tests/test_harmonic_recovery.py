import unittest
import numpy as np
from harmonic_recovery import solve,protect,modes,suite,injection,square

class Harmonic(unittest.TestCase):
    def test_modes(self):
        for n in range(4,37):
            H,s=modes(n,range(1,n//2+1))
            np.testing.assert_allclose(H@H.T,np.eye(n)-1/n,atol=1.e-13)
            np.testing.assert_allclose(2*H-np.roll(H,1,0)-np.roll(H,-1,0),H*s,atol=1.e-13)
        for k in [(0,),(1,1),(5,),(0.1,)]:
            with self.assertRaises(ValueError):modes(8,k)
        with self.assertRaises(ValueError):protect(solve(8,15,8,1,3),(4,))
        with self.assertRaises(ValueError):protect(solve(8,24,8,1,3),(2,))
    def test_exact_image(self):
        rng=np.random.default_rng(263)
        for n in [11,12,29,34]:
            N=5*n;g=solve(n,N,n,2,5)
            for bins in [(),(1,),(1,n//2),tuple(k for k in range(1,n//2+1) if k not in (2,3,4))]:
                p=protect(g,bins);H=p.H;l=g.l
                w=rng.normal(size=n);a=rng.normal(size=len(g.V))
                C=np.eye(N)[l:l+n]
                mask=np.c_[np.eye(N)[:,:l],np.eye(N)[:,l+n:],C.T@H]
                D=np.eye(N)-np.roll(np.eye(N),1,0)
                # Independent OLS solution over exterior samples AND unknown nuisance.
                fixed=C.T@w
                x=fixed-mask@np.linalg.lstsq(D@mask,D@fixed,rcond=None)[0]
                cov=mask@np.linalg.inv(mask.T@D.T@D@mask)@mask.T
                np.testing.assert_allclose(g.B@cov@g.B.T,p.shape,atol=1.e-11)
                np.testing.assert_allclose(p.matrix@w,g.B@x,atol=1.e-11)
                np.testing.assert_allclose(p.matrix@H,0.,atol=1.e-12)
                np.testing.assert_allclose(p.L@p.L,p.L,atol=1.e-12)
                self.assertAlmostEqual(square(D@x),p.energy(w),places=10)
                with self.assertRaises(ValueError):p.radius2(w,0.)
                for q in (a,np.linalg.eigh(p.shape)[1][:,-1]):
                    direction=cov@g.B.T@q/np.sqrt(q@p.shape@q)
                    for y in (x+direction,x-direction):
                        np.testing.assert_allclose(p.L@(C@y-w),0.,atol=1.e-11)
                        self.assertAlmostEqual(square(D@y),p.energy(w)+1,places=10)
                        self.assertAlmostEqual(abs(q@g.B@(y-x)),np.sqrt(q@p.shape@q),places=10)
                self.assertAlmostEqual(square(g.B@direction)/n,p.radius2(w,square(D@y)),places=10)
    def test_line(self):
        for fs in (128,160,1000):
            g,p,M=suite(fs)
            for A in M.values():np.testing.assert_allclose(A.sum(1),0,atol=1.e-11)
            a={z['method']:z for z in injection(fs,60)}
            self.assertLess(a['line60']['error'],1.e-12)
            self.assertGreater(a['bridge']['error'],1.e-4)
            self.assertGreater(np.linalg.norm(p['line60'].matrix-p['line60'].ols),1.e-6)
            b={z['method']:z for z in injection(fs,60.25)}
            self.assertGreater(b['line60']['error'],1.e-4)
            self.assertGreater(b['line60']['target'],1.e-6)
