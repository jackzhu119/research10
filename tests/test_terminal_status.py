import unittest
from terminal_status import masked_fit,table,score,partitions,sketch
import numpy as np
import pandas as pd

class TerminalStatusTests(unittest.TestCase):
    def test_unknown(self):
        x=pd.DataFrame({'label':[1,1,2],'result':[-1,1,0]})
        np.testing.assert_array_equal(table(x,2),[[1,1,0],[1,0,0]])
    def test_no_leak(self):
        t=np.random.default_rng(210).integers(0,10,(4,5))
        g=partitions(4)['axis']
        a=masked_fit(*sketch(t,g),g)
        v=t.copy()
        v[0,3],v[0,4]=v[0,4],v[0,3]
        b=masked_fit(*sketch(v,g),g)
        self.assertEqual(a.bits,b.bits)
        self.assertEqual(score(t,a),score(v,b))
