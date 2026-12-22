from itertools import product
from math import comb
from collections import Counter
import unittest
import numpy as np
from transposition import kernel,distribution,controls

class Swaps(unittest.TestCase):
    def test_explicit(self):
        for m in [1,2,3,4]:
            paths=Counter({(1,0)*m:1})
            for t in range(m+1):
                k=np.zeros(m+1)
                p=distribution(m,t)
                for x,mass in paths.items():
                    j=sum(x[::2]);k[j]+=mass
                    self.assertAlmostEqual(mass/(4*m*m)**t,p[j]/comb(m,j)**2)
                np.testing.assert_allclose(k/(4*m*m)**t,p)
                nxt=Counter()
                for x,mass in paths.items():
                    for a,b in product(range(2*m),repeat=2):
                        y=list(x);y[a],y[b]=y[b],y[a]
                        nxt[tuple(y)]+=mass
                paths=nxt
    def test_controls(self):
        for m in [2,5,20,40]:
            d=controls(m)
            np.testing.assert_allclose(d['uniform']@kernel(m)/(4*m*m),d['uniform'])
            np.testing.assert_allclose(d['tilt']@np.arange(m+1),d['swap']@np.arange(m+1))
