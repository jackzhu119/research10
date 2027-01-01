import unittest
import numpy as np
from itertools import permutations
from shared_frame import (learn,panel_order,prescribe,from_three,assignment,EDGES,
                          SITES,PAIRS,FRAMES)


class SharedFrame(unittest.TestCase):
    def test_order(self):
        self.assertEqual(tuple(panel_order(SITES,PAIRS)),tuple(range(6)))
        self.assertEqual(tuple(panel_order(SITES,[(b,a)for a,b in PAIRS[::-1]])),tuple(range(5,-1,-1)))
        for src,edges in ((SITES,PAIRS[:-1]),(SITES,PAIRS*2),(SITES,[(1,1)]),(SITES[:-1],PAIRS)):
            with self.assertRaises(ValueError):panel_order(src,edges)

    def test_coverage(self):
        x=np.zeros((2,4,6))
        x[:,:2,0]=.92;x[:,2:,1]=.89;x[:,:,5]=.83
        d=learn([x])
        self.assertEqual(d['constant'],5)
        self.assertEqual(d['frame'],0)
        self.assertEqual(d['within'],0)
        np.testing.assert_allclose(d['frame_auc'][0],.905)
        w=prescribe(x,0)
        np.testing.assert_allclose(assignment(w,x).diagonal(),[.92,.92,.89,.89])

    def test_weight_and_ties(self):
        z=np.zeros((1,2,6));x=np.ones((1,44,6))
        np.testing.assert_allclose(learn([z,x])['frame_auc'],.5)
        self.assertEqual(learn([x])['frame'],0)
        for j,frame in enumerate(FRAMES):
            w=prescribe(x,j)
            self.assertAlmostEqual(w.sum(),44)
            self.assertEqual(set(np.where(w[0,0]>0)[0]),set(EDGES[j]))
            np.testing.assert_allclose(from_three(x[...,EDGES[j]],j),w[...,EDGES[j]])

    def test_design_mask(self):
        rng=np.random.default_rng(124)
        x=rng.random((2,5,6))
        for j in range(4):
            w=prescribe(x,j)
            a=np.zeros_like(x);a[...,EDGES[j]]=x[...,EDGES[j]]
            np.testing.assert_array_equal(w,prescribe(a,j))
            np.testing.assert_array_equal(w[...,EDGES[j]],from_three(x[...,EDGES[j]],j))
            r=assignment(w,x)
            s=[np.mean((x*w[:,ix,:]).sum(-1))for ix in permutations(range(5))]
            self.assertAlmostEqual(np.mean(s),r.mean())
            self.assertAlmostEqual(s[0],r.diagonal().mean())

    def test_bad(self):
        for a in ([],[np.zeros((5,6))],[np.zeros((1,0,6))],[np.full((1,2,6),np.nan)]):
            with self.assertRaises(ValueError):learn(a)
        with self.assertRaises(ValueError):prescribe(np.zeros((1,2,6)),4)
        with self.assertRaises(ValueError):from_three([0,1,2],0)
        with self.assertRaises(ValueError):assignment(np.zeros((1,4,6)),np.zeros((1,4,6)))
