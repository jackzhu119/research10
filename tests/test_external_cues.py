import unittest
import numpy as np
import pandas as pd
from external_cues import sitstand
from external_cue_eval import cyclic

class MoreCues(unittest.TestCase):
    def test_leave_owner(self):
        a=np.array([[0,1,2],[1,2,0],[1,2,0]])
        hit=cyclic(a,np.arange(3),3)
        np.testing.assert_allclose(hit,[0,.5,.5])
        np.testing.assert_allclose(cyclic(a,np.array([0,1,1]),3),0.)
    def test_gap(self):
        v=[]
        for i in range(240):
            v.append(201)
            if i!=89:v.append(1+i%2+2*(i//120))
        x=sitstand(pd.DataFrame(dict(value=v,sample=np.arange(len(v)))))
        self.assertEqual(x.action[89],-1)
        self.assertEqual(x.action[90],1)
        self.assertEqual(x.slot[90],0)
