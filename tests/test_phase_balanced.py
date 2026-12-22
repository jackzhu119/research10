import unittest
import numpy as np
from phase_balanced import PhaseBalanced,weights
from phase_proof import exact,literal

class PhaseTest(unittest.TestCase):
    def test_common_grid(self):
        for p,q in [(1,5),(4,4),(2,3),(3,12),(6,8)]:exact(p,q)
        a,b=weights(2,3,2,2)
        np.testing.assert_allclose(a,.25)
        np.testing.assert_allclose(b,1/6)
    def test_constant(self):
        s=PhaseBalanced(3,np.array([[0,4.]]))
        for n in [1,1,7,3,6,2]:
            s.consume(np.full((n,1),3.))
        np.testing.assert_allclose(s.affine(),[[3,4]])
    def test_sign_and_gain(self):
        s=PhaseBalanced(4,np.array([[0,1.]]))
        s.consume(np.ones((5,1))*8);s.consume(np.ones((3,1))*(-2))
        np.testing.assert_allclose(s.affine(),[[3,5]])
        s.consume(np.ones((6,1))*30)
        np.testing.assert_allclose(s.affine(),[[3,5]])
    def test_fifo(self):
        rng=np.random.default_rng(176);s=PhaseBalanced(10,np.array([[0,1.],[0,1.]]));a=[]
        for p,q in [(15,16),(2,3),(4,2),(8,6),(1,3),(7,1)]:
            a.append((rng.normal(size=(p,2)),rng.normal(size=(q,2))))
            s.consume(a[-1][0]);s.consume(a[-1][1])
            np.testing.assert_allclose(s.moments(),literal(a,10),atol=1e-13)
