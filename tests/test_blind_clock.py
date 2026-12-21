import unittest
from itertools import product,permutations
import numpy as np
from blind_clock import Blind,condition,emit
from native_signal import Axes,simulate
from packet_source import synth
from blind_eval import online

class BlindTests(unittest.TestCase):
    def test_all_states(self):
        for typ in ('H','HH','HV'):
            z=synth(2,typ)
            h=Blind(typ,z.initial)
            for i,x in enumerate(z.packets):
                q=h.states()
                for y,s in list(zip(h.orders,q))[:4]:
                    check=Axes(route=typ)
                    for k,old in zip(y[:i],z.packets[:i]):check.consume(k,old)
                    np.testing.assert_allclose(check.affine(),s,atol=1e-10)
                    np.testing.assert_array_equal(simulate(x,s),emit([s],x)[0])
                votes=h.complete(x)
                self.assertTrue((votes[:,1]==len(x)).any())
    def test_no_labels_or_lookahead(self):
        z=synth(25,'HV')
        full=online(z.packets,z.route,z.initial)
        z.prompt=5-z.prompt
        z.edge[:]=1
        for q in z.packets[5:]:q[:]*=.1
        new=online(z.packets[:6],z.route,z.initial)
        for a,b in zip(full[:5],new[:5]):
            for u,v in zip(a,b):np.testing.assert_array_equal(u,v)
    def test_brute_mass(self):
        for route in ['H','HV','HH']:
            w=2*len(route);z=synth(36,route);x=z.packets[:2*w]
            result=online(x,route,z.initial)
            prob=np.prod([(v[:,1]==len(p)).mean() for (_,_,v),p in zip(result,x)])
            pp=list(permutations(range(1,w+1)))
            orders=[a+b+tuple([1]*(25-len(a+b))) for a,b in product(pp,repeat=2)]
            actual=(z.engine().mismatch(orders,stop=2*w)==2*w).mean()
            self.assertAlmostEqual(prob,actual)
