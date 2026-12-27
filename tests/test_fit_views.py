import unittest
import pandas as pd
import numpy as np
from fit_views import paired,detect


class FitAudit(unittest.TestCase):
    def test_blank(self):
        self.assertEqual(len(detect(np.array([],int))),0)
        x=np.array([1300,1425,2248,2273])
        np.testing.assert_equal(detect(x),[0,0,1,1])
        with self.assertRaises(ValueError):detect(x[[1,0]])

    def test_character_codes(self):
        sample=[100,100,174,174,188,188,260,260]
        names=['target','A','nontarget','_','preview','inquiry_preview','B','nontarget']
        a=pd.DataFrame(dict(sample=sample,trial_type=names,value=[30,2,29,28,31,32,3,29]))
        s,t,c=paired(a)
        np.testing.assert_equal(t,[1,0,0]);np.testing.assert_equal(c,[1,27,2])
        a['value']=1
        for first,second in zip((s,t,c),paired(a)):np.testing.assert_equal(first,second)
        with self.assertRaises(ValueError):paired(a.iloc[1:])
