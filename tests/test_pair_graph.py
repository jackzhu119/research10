import unittest
from itertools import product
import numpy as np
from pair_graph import constant,graph,components,analog,arena,integer,display
from pair_graph_audit import literal,simulate

class TestGraphs(unittest.TestCase):
    def test_onset(self):
        self.assertEqual(constant(4,2,5),2)
        for L in range(2,11):
            for n in range(1,14):
                for M in range(1,24):
                    g=graph([n]*M,L)
                    self.assertEqual(len(set(components(M,g))),constant(M,n,L))
        literal([2,1,3,2,1,2],4,graph([2,1,3,2,1,2],4,[4]))
    def test_orientations(self):
        g={2:(0,1),3:(1,2)}
        with self.assertRaises(ArithmeticError):analog(4,g,{2:(1,1),3:(1,1)})
        labels,pred=analog(4,g,{2:(1,1),3:(1,0)})
        self.assertEqual(pred,(0,0,1,1))
    def test_arena(self):
        for M in range(1,9):
            expected,mask=arena(M)
            for m in range(1<<(M-1)):
                pred=sum(((mask[j]>>m)&1)<<(j-1) for j in range(1,M))
                self.assertEqual(m,pred)
        rows={2:(0,1)}
        images={2:{(0,0):0.,(0,1):204.2,(1,0):987.,(1,1):2000.}}
        self.assertEqual(integer(3,rows,images,{2:204})[:2],(2,2))
        self.assertEqual(integer(3,rows,images,{2:205})[:2],(0,0))
    def test_hardware(self):
        for ld in ([4]*11,[3,5,4,5,3,5,6,4]):
            for t in simulate(ld,10,338):
                self.assertEqual(t['integer_excluded'],0)
                self.assertEqual(t['analog_errors'],0)
