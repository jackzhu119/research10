import unittest
from itertools import product,permutations
import numpy as np
from orient import restore,feasible,score,maximum,schedule
from packet_source import synth
from permutation_clock import Clocks
class OrientationTests(unittest.TestCase):
    def test_restore_every_solution(self):
        for route in ('H','HH','HV'):
            d=2*len(route);z=synth(128,route)
            q=Clocks(z.packets[:2*d+1],route,z.initial)
            all_p=list(permutations(range(1,d+1)))
            labels=np.array([a+b+(1,) for a,b in product(all_p,repeat=2)])
            full=labels[q.mismatch(labels)==len(q.n),:-1]
            solutions=feasible(q)
            self.assertEqual(len(full),len(solutions))
            self.assertEqual(set(map(tuple,full)),set(map(tuple,solutions)))
    def test_held(self):
        x=np.random.default_rng(174).normal(size=(24,2));u=slice(4,8)
        f=score(x,u);x[u]*=-10000
        np.testing.assert_array_equal(f,score(x,u))
        np.testing.assert_array_equal(f[u],np.zeros((4,4)))
        np.testing.assert_array_equal(schedule(f)[u],np.full((4,4),.25))
    def test_axis(self):
        pool=restore(np.array([[1,2,3,4]*6]),'HH')
        a=maximum(np.zeros((24,4)),pool)
        np.testing.assert_array_equal(a[0],[.5,.5,0.,0.])
        np.testing.assert_array_equal(a[2],[0.,0.,.5,.5])
