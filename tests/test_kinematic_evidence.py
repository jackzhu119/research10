from kinematic_evidence import *
from itertools import permutations,product
import unittest
class Groups(unittest.TestCase):
    def test_subgroups(self):
        m=(1,2,1,2);n=sum(m)
        g=np.random.default_rng(276)
        a=g.lognormal(size=(3,n,4));x=g.random(a.shape)
        c,p=smaller_groups(m,a,x)
        h=np.array(sorted(set(permutations(np.repeat(np.arange(4),m)))))
        for i in range(len(x)):
            weights=a[i,np.arange(n),h].prod(-1)
            def mass(o):
                return weights@x[i,o,h].prod(-1)
            s=[mass(np.roll(np.arange(n),j))for j in range(n)]
            b=[mass(np.arange(n)^np.repeat(z,2))for z in product(range(2),repeat=n//2)]
            self.assertAlmostEqual(c[i],np.log(s[0]/np.mean(s)))
            self.assertAlmostEqual(p[i],np.log(b[0]/np.mean(b)))
    def test_null(self):
        g=np.random.default_rng(7)
        a=g.random((4,16,4));x=np.ones_like(a)
        for v in [smaller_groups((4,)*4,a,x),smaller_groups((4,)*4,x,a)]:
            np.testing.assert_allclose(v,0.,atol=1.e-13)
