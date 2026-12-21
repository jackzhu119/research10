import unittest
from tava_replay import exclude
import numpy as np
class Tava(unittest.TestCase):
    def test_projection_preserves_order(self):
        import itertools,collections
        full=itertools.permutations(range(4))
        v=collections.Counter(tuple(i for i in z if i!=3) for z in full)
        self.assertEqual(len(v),6)
        self.assertEqual(set(v.values()),{4})
    def test_one_step(self):
        rng=np.random.default_rng(17)
        p=rng.dirichlet(np.ones(4),11)
        for k in [3,4]:
            t=np.exp(exclude(np.log(p),k))
            np.testing.assert_allclose(t[::4],1/k)
            for j in range(1,len(t)):
                if j%4:
                    v=1-p[j-1,:k]
                    np.testing.assert_allclose(t[j],v/v.sum())
