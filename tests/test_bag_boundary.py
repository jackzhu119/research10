import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from bag_boundary import origin,expectation


class TestBoundary(unittest.TestCase):
    def test_linear_identity(self):
        rng=np.random.default_rng(23)
        t=np.arange(40)*61
        x=rng.normal(size=(t.max()+400,4))
        w=x[t[:,None]+np.arange(400)]
        np.testing.assert_allclose(w.sum(0)[:-61]-w.sum(0)[61:],w[0,:-61]-w[-1,61:],atol=1.e-13)

    def test_exact_white_expectation(self):
        # Orthogonal impulse basis gives the exact second moment.
        n=33;dt=5
        ids=np.array([2,0,1,0,2,1])
        for t in [np.arange(6)*dt,np.array([0,5,14,18,20,23])]:
            a=np.eye(t.max()+n)[t[:,None]+np.arange(n)]
            q=origin(np.stack([a[ids==j].sum(0)for j in range(3)]),dt)
            np.testing.assert_equal(q,expectation(t,ids,dt,n))
        with self.assertRaises(ValueError):origin(a,n)
