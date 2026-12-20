from unittest import TestCase
import numpy as np
from scalar_motion import discover,alternatives

class ScalarMotion(TestCase):
    def test_scalar(self):
        r=np.random.default_rng(59)
        for kind in (0,1):
            for _ in range(8):
                x=r.normal(size=(1800,23))
                contact=r.choice(x.shape[1],2,replace=False)
                row=np.eye(2) if kind==0 else np.array([[1,-1],[1,1]])/np.sqrt(2)
                z=x[:,contact]@row
                a=alternatives(x[:,contact])
                np.testing.assert_allclose(a[:,kind],abs(z).max(1))
                np.testing.assert_allclose(a[:,2],np.linalg.norm(z,axis=1))
                y=abs(z[:,::-1]*r.choice([-1,1],2)*r.uniform(.5,3)).max(1)
                fitted=discover([(x,y)])
                self.assertEqual(fitted.basis,kind)
                self.assertEqual(set(fitted.sites),set(contact))
                self.assertAlmostEqual(fitted.values[kind],1.)
