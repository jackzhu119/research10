import unittest
import numpy as np
from order_evidence import features,regression,Pair,oracle,sources
from order_evidence_eval import predict

class PairEvidence(unittest.TestCase):
    def test_features(self):
        x=np.random.default_rng(50).normal(size=(50,3,500))
        a,z=features(x)
        self.assertEqual(a.shape,(50,60))
        np.testing.assert_allclose(a,-features(x[:,::-1])[0],rtol=0,atol=1.e-11)
        np.testing.assert_allclose(a,features(x*1e9)[0],rtol=0,atol=1.e-11)
        self.assertEqual(features(x*0.)[1].sum(),3000)
        self.assertNotIn('Graz2a',sources('Graz2b'))
    def test_causal(self):
        z=np.arange(8.)
        group=[np.arange(3),np.arange(3,8)]
        p,lag,slot=predict(z,group)
        self.assertEqual(p.tolist(),[0,1,2,3,1,5,1,7])
        for k in range(8):
            t=z.copy();t[k:]+=1.e8
            np.testing.assert_array_equal(p[:k],predict(t,group)[0][:k])
        a=Pair()
        self.assertEqual([a.read(s) for s in [101,102,-21,-24]],[101,1,-21,-3])
        self.assertEqual(oracle(np.arange(4.),np.tile([0,1],2)).tolist(),[0,1])
