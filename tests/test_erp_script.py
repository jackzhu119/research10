import unittest
import numpy as np
from erp_script import templates,readout,known_blocks,MODELS


class ERP(unittest.TestCase):
    def test_blind(self):
        rng=np.random.default_rng(1)
        a=rng.random((33,60))<.2
        b=rng.random((36,60))<.2
        z=templates(a,b)
        pos=rng.permuted(np.broadcast_to(np.arange(60),(36,60)),axis=1)
        pos[3]=-1
        eeg=rng.normal(size=pos.shape)
        for k in MODELS:
            d,h=readout(z[k],pos,eeg)
            other,_=readout(z[k],pos,rng.normal(size=pos.shape)*1000)
            np.testing.assert_array_equal(d,other)
            np.testing.assert_array_equal(h[3],eeg[3])
            self.assertEqual(np.ptp(d[3]),0)
            if k=='script':
                for j in (0,1,2,4):
                    v=b[j,pos[j]]
                    self.assertGreater(h[j,v].min(),h[j,~v].max())
                    self.assertEqual(len(np.unique(d[j])),2)

    def test_abstain(self):
        p,t=known_blocks(np.array([[2,1,7],[1,0,9],[4,3,7],[2,4,11]]),6,3)
        np.testing.assert_array_equal(p,np.array([[2,1,0],[-1,-1,-1]]))
