"""Numerical recovery without changing the target loss or train split."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from scipy.special import softmax
from marker_inference import event_fit

class ConditionalConvergence(unittest.TestCase):
    def test_newton_affine_and_constant(self):
        rng=np.random.default_rng(446)
        z=rng.normal(size=(180,12,6))
        z[:,:,4]=z[:,:,1]*2
        z[:,:,5]=1.
        y=np.argsort(z[:,:,0]+rng.normal(size=z.shape[:2]),axis=1).argsort(1)>=10
        a=event_fit(z,y)
        fail=SimpleNamespace(x=np.zeros(6),success=False,jac=np.ones(6))
        with patch('marker_inference.minimize',return_value=fail):
            b=event_fit(z,y)
        np.testing.assert_allclose(z@a,z@b,rtol=0,atol=1e-6)
        q=z-z.mean(1,keepdims=True)
        scale=np.sqrt((q*q).mean((0,1)))
        scale[scale==0]=1.
        P=softmax(q@b,axis=1)
        grad=(q/scale).reshape(-1,6).T@(P*y.sum(1)[:,None]-y).ravel()+b*scale
        self.assertLess(np.linalg.norm(grad),1e-7)
        self.assertEqual(b[-1],0)
if __name__=='__main__':unittest.main()
