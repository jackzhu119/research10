import unittest
import numpy as np
import pandas as pd
from eye_tracker import assess,summarize,FIELDS

class Timing(unittest.TestCase):
    def test_clock_strict(self):
        t=np.arange(40)*8000+5000
        a=pd.DataFrame(dict(RecordingTimestamp=np.stack([t-3,t]).T.ravel(),EventMarkerValue=np.tile([0,1],40)))
        z=dict(anchor=t,fix=t-1000,duration=np.full(40,4000),recorded=340000,nrow=340000)
        self.assertTrue(assess(a,z,False)['strict'])
        self.assertFalse(assess(a,z,True)['strict'])
        z['fix'][12]-=501
        self.assertFalse(assess(a,z,False)['strict'])
        z['fix'][12]+=501
        a.loc[1,'EventMarkerValue']=0
        self.assertFalse(assess(a,z,False)['strict'])
    def test_half_open_missing(self):
        a=pd.DataFrame(np.zeros((3,len(FIELDS))),columns=FIELDS)
        a.RecordingTimestamp=[1,2,3];a[FIELDS[3]]=[30,60,90]
        a.loc[1,'ValidityLeft']=4
        m=summarize(a,np.array([1,2,3,np.nan]),np.array([3,4,4,np.nan]))
        np.testing.assert_array_equal(m[:,0],[45,75,90,np.nan])
        np.testing.assert_array_equal(m[:,2],[30,90,90,np.nan])
