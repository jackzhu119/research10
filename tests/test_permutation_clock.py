from itertools import permutations
import unittest
import numpy as np
from native_signal import Axes,simulate
from packet_source import synth
from permutation_clock import Clocks,compare
class Permutations(unittest.TestCase):
    def test_against_scalar(self):
        for kind in ('H','HH','HV'):
            z=synth(31,kind)
            w=2*len(kind)
            clock=z.engine()
            with self.assertRaises(ValueError):clock.mismatch([[0]*25])
            self.assertEqual(clock.mismatch([z.prompt])[0],25)
            for start in (0,w,2*w,5*w if w==4 else 10*w):
                cand,labels,actual=compare(clock,z.prompt,start)
                masked=z.prompt.copy();masked[start:start+w]=0
                other=compare(clock,masked,start)[2]
                np.testing.assert_array_equal(actual,other)
                for order,stop in zip(cand,actual,strict=True):
                    m=Axes(route=kind)
                    masked[start:start+w]=order
                    t=25
                    for i,(x,k) in enumerate(zip(z.packets,masked,strict=True)):
                        if i>=start and simulate(x,m.affine())[1]!=len(x):
                            t=i;break
                        m.consume(k,x)
                    self.assertEqual(stop,t)
                if kind=='HH':
                    for i in range(12):
                        a,b=actual[labels==i]
                        self.assertEqual(a,b)
    def test_first_uses_no_current_label(self):
        q=synth(231,'HV')
        x=q.engine()
        before=np.tile(q.prompt,(4,1))
        before[:,0]=[1,2,3,4]
        self.assertTrue((x.mismatch(before,0,1)==1).all())
