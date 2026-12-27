import unittest
import numpy as np
from invariant_auc import evaluate,frontier,worst,plans


class ProtectedAUC(unittest.TestCase):
    def test_distortion_at_full_neutrality(self):
        w=np.array([[2,3],[3,0]])
        b=[0,1]
        self.assertEqual(worst(w,b),(.375,.375))
        v,limit=frontier(w,b,.5)
        np.testing.assert_equal(v,[[2,1],[1,0]])
        self.assertEqual(limit,.25)
        self.assertEqual(frontier(w,b,.25)[1],0.)
        np.testing.assert_equal(plans(w,b)['protected'],[[2,0],[0,0]])
        with self.assertRaises(ValueError):frontier(np.array([[0,3],[1,0]]),b,1.)

    def test_shift_only_vs_static(self):
        packet=[([1,0],[1,0],{'f':[1,0],'strong':[-.5,0],'both':[.5,0]}),
                ([1,0],[0,1],{'f':[0,1],'strong':[-.5,0],'both':[-.5,1]})]
        k,w,res=evaluate(packet,{0:0,1:1})
        self.assertEqual(res['reciprocal']['auc']['f'],.5)
        self.assertEqual(res['reciprocal']['auc']['both'],.5)
        self.assertEqual(res['reciprocal']['auc']['strong'],0.)
        self.assertIsNone(res['protected']['auc']['both'])
        self.assertEqual(res['protected']['mass'],0.)

    def test_invariance_at_equal_levels(self):
        rng=np.random.default_rng(518)
        x=np.arange(12)
        b=x%3
        v=[]
        for j in range(20):
            y=rng.permutation(x)<4
            z=rng.normal(size=len(x))
            v.append((y,x,dict(wave=z,offset=b,combined=z+b)))
        _,w,h=evaluate(v,dict(zip(x,b)))
        a=h['protected']
        self.assertGreater(a['mass'],0)
        self.assertLess(a['mass'],h['equal_levels']['mass'])
        self.assertAlmostEqual(a['auc']['offset'],.5)
        self.assertAlmostEqual(a['auc']['wave'],a['auc']['combined'])
        with self.assertRaises(ValueError):evaluate(v,{})
        with self.assertRaises(ValueError):worst(w,np.full(12,np.nan))
