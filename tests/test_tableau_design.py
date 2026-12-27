import sys,unittest
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'src'),str(root/'audit')]
from real_composition import partitions
from paired_isometry import pair_map
from axis_composition import joint_weights
from size_estimands import joint_prob,TAGS
from unit_transfer import normalized
from learn_composition import FEATURES,POLICY


class BalancedTests(unittest.TestCase):
    def test_complements(self):
        C=np.diag([1.4,.8,.7,1.3,1,1])
        T=np.eye(6)[:2]
        A,q=pair_map(C,T)
        self.assertEqual(q['capacity'],4)
        for h in A:
            np.testing.assert_allclose(h@C@h.T,np.eye(2),atol=1e-10)
            np.testing.assert_allclose(h@h.T,np.eye(2),atol=1e-10)
        self.assertIsNone(pair_map(2*np.eye(6),T)[0])

    def test_rectangles(self):
        r=np.arange(72)
        masks=np.r_[(r[None,:]//9==np.arange(8)[:,None]),(r[None,:]%9==np.arange(9)[:,None])]
        axes,c=partitions(masks)
        self.assertEqual(sorted(map(len,axes)),[8,9])
        np.testing.assert_equal(np.unique(c),np.arange(17))
        self.assertIsNone(partitions(masks[:-1]))

    def test_nonuniform(self):
        t=np.array([[0,0],[1,1],[3,0],[1,2],[2,2],[0,0]])
        for z in [1,3]:
            q=joint_weights(t,z)
            self.assertTrue(np.isclose(q.sum(),1))
            np.testing.assert_allclose(q@t,z/2,atol=1.e-9)
        self.assertIsNone(joint_weights(np.array([[0,0],[0,2]]),1))
        for h in (False,True):
            p=joint_prob(t,h)
            self.assertTrue(np.isclose(p.sum(),1))
            np.testing.assert_allclose(p@t,[1.5,1.5]if h else [3/8,3/9],atol=1.e-9)
        self.assertIsNone(joint_prob(np.array([[0,0],[1,1]]),False))

    def test_input_units_and_tags(self):
        self.assertEqual(set(TAGS),{(p,f)for p in POLICY for f in FEATURES})
        self.assertEqual(TAGS[1],('uniform','joint'))
        x=np.random.default_rng(20).normal(size=(20,6,168));x[0,:,:96]=0
        q=normalized(x)
        x[:,:,:96]*=np.logspace(-6,6,20)[:,None,None]
        np.testing.assert_allclose(q,normalized(x),atol=1.e-10)
        np.testing.assert_allclose(q[0,:,:96],0)


if __name__=='__main__':unittest.main()
