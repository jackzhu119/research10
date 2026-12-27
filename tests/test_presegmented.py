import numpy as np
import unittest
from epoch_reference import adjacent,complete,preserve,features
from safe_epochs import group,allocate,split,audit


class PresegmentedTests(unittest.TestCase):
    def test_reference(self):
        x=np.random.default_rng(550).normal(size=(850,7))
        s=np.array([20,94,140,452,521,602])
        b=np.array([0,0,0,1,1,1])
        w=x[s[:,None]+np.arange(231)]
        t,v,q=complete(w,b)
        np.testing.assert_array_equal(t,[0,74,120,0,69,150])
        np.testing.assert_array_equal(v,[74,46,69,81])
        self.assertEqual(q['composed_edges'],6)
        self.assertEqual(q['matched_boundaries'],0)
        self.assertEqual(q['unequal_scalars'],0)
        w[1,100,0]+=1
        self.assertEqual(complete(w,b)[2]['complete_epochs'],3)

    def test_periodic_and_flat(self):
        x=np.tile([1.,3.],40).reshape(2,40,1)
        lag,n=adjacent(x)
        self.assertEqual(lag[0],-1)
        self.assertGreater(n[0],1)
        self.assertEqual(adjacent(x*0)[1][0],0)

    def test_no_signal_loss_in_bins(self):
        x=np.random.default_rng(31).normal(size=(11,350,8))
        y=preserve(x,51)
        np.testing.assert_array_equal(preserve(x[:,:,5],51),y[:,:,5])
        np.testing.assert_allclose(features(x),features(y),atol=1.e-13)
        self.assertFalse(np.array_equal(x,y))

    def test_split(self):
        e=np.array([[0,1,51],[1,2,59],[3,6,55],[3,4,8],[4,6,3]])
        labels=group(9,e)
        # An incoherent time triangle cannot be split across folds either.
        self.assertEqual(labels[6],labels[4])
        p=split(9,e,3,seed=2)
        self.assertEqual(audit(p,e)['retention'],1.)
        np.testing.assert_array_equal(np.bincount(p),[3]*3)
        self.assertEqual(audit(np.arange(9)%2,e)['exposed'],6)
        with self.assertRaises(ValueError):allocate(labels,6)
        with self.assertRaises(ValueError):split(6,e,2)
        with self.assertRaises(ValueError):audit(np.ones(9,int),e)

    def test_purge(self):
        e=np.array([[0,1],[1,2],[2,3]])
        a=audit(np.arange(4)%2,e)
        self.assertEqual(a['exposed'],4)
        self.assertEqual(a['kept'],0)
        self.assertEqual(a['crossing'],3)
        self.assertEqual(audit(np.array([0,0,1,1]),e)['kept'],2)
