import unittest
import numpy as np
from multisite_source import sample,columns,Section,gdf125
from multisite_prepare import combine

class Windows(unittest.TestCase):
    def test_anchors_and_cut(self):
        for fs in [200,250,256,1000]:
            rng=np.random.default_rng(101)
            y=rng.normal(size=(3,fs*5))
            a=sample(y,fs,[fs])
            self.assertEqual(a.shape,(1,3,500))
            np.testing.assert_array_equal(a,sample(y[None,:,:],fs,[fs]))
            y[:,int(3.5*fs):]=1.e10
            np.testing.assert_array_equal(a,sample(y,fs,[fs]))
            with self.assertRaises(ValueError):sample(y,fs,[fs,fs+1])
        with self.assertRaises(ValueError):gdf125(b'truncated')
        self.assertEqual(columns(['F3','C4','C3','Cz']),[2,3,1])
        with self.assertRaises(ValueError):columns(['C3','C4','Cz','CZ'])
    def test_flag_is_not_a_mask(self):
        x=np.zeros((3,3,500));x[2,0,0]=np.nan
        v=combine([Section(1,2,np.array([1,1,0]),x,np.arange(3),'test',[False,True,False])])
        self.assertEqual(v['valid'].tolist(),[True,True,False])
        self.assertEqual(v['flag'].tolist(),[False,True,False])
