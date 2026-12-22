import unittest
import numpy as np
import pandas as pd
from eye_clocks import transitions

class TransitionTest(unittest.TestCase):
    def test_gaps_and_cue_order(self):
        s=pd.Series(['Welcome',None,'Fixation','Fixation',None,'Left',None,'Left','Random',None,'Fixation','Right','Random',None,'Goodbye'])
        np.testing.assert_array_equal(np.stack(transitions(s)),[[2,10],[5,11],[8,12],[0,1]])
        for idx in [2,5,8,10,11]:
            x=s.copy()
            x.loc[idx]='unobserved'
            with self.assertRaises(ValueError):transitions(x)
    def test_duplicate_labels_use_intervening_states(self):
        s=pd.Series(['Fixation','Left','Random','Fixation','Left','Random','Fixation','Right','Random'])
        np.testing.assert_array_equal(transitions(s)[3],[0,0,1])
