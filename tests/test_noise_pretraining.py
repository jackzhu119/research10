import sys,unittest
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'src'),str(root/'audit')]
from noise_pretraining import *
class TestSignedLags(unittest.TestCase):
    def test_fft(self):
        rng=np.random.default_rng(1)
        z=rng.normal(size=(6,135,8));r=directed(z,42)
        for t in range(-42,43):
            b=z[:,max(0,-t):min(135,135-t)]
            a=z.sum(0)[max(0,t):min(135,135+t)]
            np.testing.assert_allclose((b*a).mean((1,2)),r[:,t+42],atol=1e-10)
    def test_permutation(self):
        rng=np.random.default_rng(11)
        a=rng.normal(size=(4,400,31))
        ix=np.array([3,1,2,0])
        z,_=features(a)
        np.testing.assert_allclose(z[ix],features(a[ix])[0],atol=1.e-10)
        np.testing.assert_allclose(z[:,::-1],features(a[:,::-1])[0],atol=1.e-10)
