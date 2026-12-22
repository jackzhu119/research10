import unittest
import numpy as np
from phase_test import delayed,auxiliary

class NeutralTest(unittest.TestCase):
    def test_stability(self):
        rng=np.random.default_rng(177)
        x=[rng.normal(size=j) for j in [7,9,3,4,12,4]]
        r=list(delayed(x,30))
        y=[v.copy() for v in x]
        y[2][:]=500
        u=list(delayed(y,30))
        np.testing.assert_array_equal(u[0],r[0])
        np.testing.assert_array_equal(u[1][[0,3,4,5,6]],r[1][[0,3,4,5,6]])
        self.assertFalse(np.allclose(r[1][1],u[1][1]))
        np.testing.assert_allclose(r[0][0],r[0][5])
    def test_same_grid(self):
        rng=np.random.default_rng(176)
        q=[rng.normal(size=20) for _ in range(8)]
        for d in delayed(q,25):np.testing.assert_allclose(d[0],d[6])
