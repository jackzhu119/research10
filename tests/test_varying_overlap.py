import unittest
import numpy as np
from waveform_overlap import compatible
from multichannel_overlap import consensus
from varying_overlap import varying


class ActiveVariation(unittest.TestCase):
    def test_exact(self):
        rng=np.random.default_rng(188)
        for i in range(25):
            x=rng.integers(0,3,size=(14,9,4)).astype('float32')
            x[:7]=0
            x[5:,2:,1]=0
            x[8,2:,:]=x[9,:7,:]+2
            e=consensus(x)
            ref=[(i,j,t)for i,j,t in e if any(np.ptp(x[i,t:,k])>0 and np.ptp(x[j,:-t,k])>0 for k in range(4))]
            self.assertEqual(set(ref),set(map(tuple,varying(x,e))))
        self.assertEqual(len(varying(x[:5],consensus(x[:5]))),0)
