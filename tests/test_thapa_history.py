import numpy as np
import unittest
import pandas as pd
from thapa_history import recency,credits,streamed,predicted
class ChoiceTest(unittest.TestCase):
    def test_rank_and_unseen(self):
        np.testing.assert_equal(recency([3,2,1,1]),np.eye(4)[[3,0,1,2]])
        z=recency([1,2])
        np.testing.assert_equal(z[0],[0,0,.5,.5])
        np.testing.assert_equal(z.sum(0),np.ones(4))
    def test_credit(self):
        np.testing.assert_array_equal(credits([[1,2,2],[1,3,4]],[1,1]),[.5,0])
    def test_gap_and_causality(self):
        t=pd.DataFrame(dict(person=1,day=[1]*4+[2]*6,run=1,trial=[1,2,3,4]+list(range(1,7)),
              valid=[True]*6+[False]+[True]*3,y=[1,0,2,3,0,1,3,2,3,1]))
        s,q=predicted(t)
        self.assertEqual(s.previous.tolist(),[-1,0,-1,2,3])
        t.loc[[5,6],'y']=0
        a,b=predicted(t)
        np.testing.assert_equal(q,b)
        t.loc[7,'y']=0
        a,b=predicted(t)
        np.testing.assert_equal(q[:3],b[:3])
