import numpy as np
import pandas as pd
import unittest
from paired_movement import adjacent,predict

class PairTest(unittest.TestCase):
    def test_nonoverlap(self):
        d=pd.DataFrame(dict(site=[0,0,0,0,0,1,1],i=[2,0,1,3,4,1,0],x=[0,1,2,1,8,7,6],y=[1,1,2,0,2,1,1]))
        a,b=adjacent(d,['site'],'i')
        self.assertEqual(a.i.tolist(),[0,2,0])
        self.assertEqual(b.i.tolist(),[1,3,1])
        np.testing.assert_array_equal(predict(a,b,'y',['x']).x,[0.,1.,.5])
        d.loc[0,'i']=1
        with self.assertRaises(ValueError):adjacent(d,['site'],'i')
