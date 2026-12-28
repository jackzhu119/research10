"""S575. Factors through only the measured electrodes. Independent algebraic checks."""
import unittest
import numpy as np
from scipy.linalg import helmert
from rest_mdm import (Conditional, subset, measured, normalize, MOTOR, FULL,
                      score, invroot, interpolate, shift, template, projected_head)


def gaussian_kl(s,r):
    v=np.linalg.solve(r,s)
    return .5*(np.trace(v)-len(s)-np.linalg.slogdet(v)[1])


class RestInvariant(unittest.TestCase):
    def test_conditional(self):
        rng=np.random.default_rng(107)
        for n in [2,4,6,13]:
            for k in range(1,n):
                u=rng.normal(size=(n,n));R=u@u.T+.3*np.eye(n)
                w=rng.normal(size=(n,n))
                P=np.linalg.qr(w)[0][:k]
                x=rng.normal(size=(n,n+6))
                s=x@x.T
                a=P@s@P.T
                op=Conditional.from_reference(P,R)
                y=op.lift(a)
                self.assertGreater(np.linalg.eigvalsh(y)[0],0.)
                np.testing.assert_allclose(P@y@P.T,a,atol=2e-10)
                np.testing.assert_allclose(op.lift(P@R@P.T),R,atol=2e-10)
                np.testing.assert_allclose(op.lift(7*a),7*y,atol=1e-9)
                np.testing.assert_allclose(Conditional.from_reference(P,R*.23).lift(a),y,atol=1e-9)
                tau=np.trace(np.linalg.solve(P@R@P.T,a))/k
                self.assertAlmostEqual(gaussian_kl(y,tau*R),gaussian_kl(a,tau*P@R@P.T),places=9)
                self.assertLessEqual(gaussian_kl(y,tau*R),gaussian_kl(s,tau*R)+1e-10)
                self.assertLess(gaussian_kl(y,tau*R),gaussian_kl(y,1.5*tau*R))
                self.assertEqual(np.linalg.matrix_rank(op.D,tol=1e-9),n-k)

    def test_known_loss_before_reference(self):
        rng=np.random.default_rng(575)
        x=rng.normal(size=(14,200))
        x-=x.mean(axis=1,keepdims=True)
        def physical(z):
            c=helmert(len(z))@z
            return normalize(c@c.T)
        visible=[FULL.index(n)for n in MOTOR]
        all7=physical(x[visible])
        for i,ch in enumerate(MOTOR):
            keep=[FULL.index(t)for t in MOTOR if t!=ch]
            P=subset(MOTOR,[n for n in MOTOR if n!=ch])
            z=measured(all7,P)
            for method in ['average','spline']:
                L=interpolate(i,method)
                np.testing.assert_allclose(P@L,np.eye(5),atol=1e-10)
            np.testing.assert_allclose(z,physical(x[keep]),atol=1e-10)
            # Replace the missing electrode's signal and all non-mounted sensors.
            xp=x.copy()
            xp[[j for j in range(14)if j not in keep]]=40*rng.normal(size=(8,200))
            xp+=rng.normal(size=(1,200))
            zp=measured(measured(physical(xp),subset(FULL,MOTOR)),P)
            np.testing.assert_allclose(zp,z,atol=2e-10)
            op=Conditional.from_reference(P,all7)
            np.testing.assert_allclose(normalize(op.lift(z)),all7,atol=1e-10)
            with self.assertRaises(ValueError):op.lift(all7)
            with self.assertRaises(ValueError):Conditional.from_reference(P,np.zeros((6,6)))

    def test_asymmetric_detector(self):
        rng=np.random.default_rng(210)
        q=rng.normal(size=(5,2,6,25))
        c=normalize(q@q.swapaxes(-1,-2))
        u=invroot(c);s=np.arange(1,6)
        np.testing.assert_allclose(template(u),c,atol=1e-11)
        x=c.reshape(10,6,6)
        d=score(x,u,s)
        np.testing.assert_allclose(np.array([score(x,a,b)for a,b in zip(u,s)]),d,atol=1e-12)
        self.assertTrue((np.diag(d[:,::2])<0).all())
        self.assertTrue((np.diag(d[:,1::2])>0).all())
        v=subset(MOTOR,MOTOR[:-1])
        np.testing.assert_allclose(template(projected_head(u,v)),measured(c,v),atol=1e-11)
        np.testing.assert_allclose(shift(d),d.sum(1)/42.)
        with self.assertRaises(ValueError):shift(np.ones((5,21)))
