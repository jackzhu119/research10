import unittest
from itertools import permutations,product
import numpy as np
from anchored import posterior
from packet_source import synth
from permutation_clock import Clocks
class AnchoredTests(unittest.TestCase):
    def test_literal_brute_force(self):
        for route in ('H','HH','HV'):
            z=synth(41,route);w=2*len(route);n=w*3+1
            clock=Clocks(z.packets[:n],route,z.initial)
            prefix=z.prompt[:w]
            p,s=posterior(clock,prefix)
            items=list(permutations(range(1,w+1)))
            allpaths=np.array([tuple(prefix)+a+b+(1,) for a,b in product(items,repeat=2)])
            mismatch=clock.mismatch(allpaths,w)
            for j in range(w,n+1):
                left=allpaths[mismatch>=j,w:3*w]
                expected=np.stack([(left==i).mean(0) for i in range(1,w+1)],-1)
                np.testing.assert_allclose(p[j,w:],expected,rtol=0,atol=1e-12)
                self.assertTrue(s[j])
    def test_future(self):
        z=synth(320,'HV');u=posterior(z.engine(),z.prompt[:4])
        z.prompt[4:]=1
        for a in z.packets[12:]:a[:]*=.4
        v=posterior(z.engine(),z.prompt[:4])
        np.testing.assert_array_equal(u[0][:13],v[0][:13])
