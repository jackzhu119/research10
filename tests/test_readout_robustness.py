import sys
import unittest
from pathlib import Path
import numpy as np
from sklearn.covariance import oas
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'src'),str(root/'audit')]
from readout_robustness import oas_matrices,tangent,ranks,linear_svm,xlda


class Robustness(unittest.TestCase):
    def test_oas(self):
        rng=np.random.default_rng(4)
        x=rng.normal(size=(10,16,4))
        x[:,:,0]*=3
        a=oas_matrices(x)
        for b,m in zip(a,x):
            np.testing.assert_allclose(b,oas(m)[0],atol=1.e-10)
        z=tangent(a,np.eye(4))
        np.testing.assert_allclose((z*z).sum(1),(np.log(np.linalg.eigvalsh(a))**2).sum(1),atol=1.e-10)

    def test_rank(self):
        z=np.arange(40).reshape(2,20)
        for scheme in ['pass_rank','block_rank']:
            self.assertTrue(np.array_equal(ranks(z,scheme),ranks(z**3,scheme)))

    def test_flash(self):
        rng=np.random.default_rng(42)
        x=rng.normal(size=(180,12,31));y=np.arange(180)%4==0
        x[y,3:8,16]+=3
        Y=y[:120]
        for f,q in [(xlda,x),(linear_svm,x.reshape(len(x),-1))]:
            a=f(q[:120],Y,q[120:])
            self.assertGreater(a[y[120:]].mean(),a[~y[120:]].mean())
