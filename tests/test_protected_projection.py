import unittest
import numpy as np
from protected_projection import reflect,operate,credit,assign_prior,combine,restricted


class Reflection(unittest.TestCase):
    def test_affine(self):
        rng=np.random.default_rng(513)
        x=rng.normal(size=(31,16,8)).astype('float32')
        w=rng.normal(size=128)
        for v in [w,w*0]:
            y,e=operate(x,v)
            self.assertLess(e['relative_score'],1.e-12)
            self.assertLess(e['gram_change'],1.e-12)
            self.assertLess(e['twice'],1.e-12)
            self.assertLess(e['stored_twice'],1.e-5)
            pi=rng.permutation(len(x))
            yp,_=operate(x[pi],v)
            np.testing.assert_equal(y[pi],yp)
        with self.assertRaises(ValueError):reflect(x,np.arange(2))

    def test_alignment(self):
        p=np.arange(5)/4
        h=np.array([3,0,2,4,1])
        r=assign_prior(h,p)
        np.testing.assert_equal(r[h],p)
        np.testing.assert_equal(assign_prior(-np.ones(5,int),p),.5)
        with self.assertRaises(ValueError):assign_prior(np.zeros(5,int),p)
        c=combine(np.zeros(5),p)
        self.assertTrue(np.isneginf(c[0])and np.isposinf(c[-1]))
        self.assertEqual(credit(c,np.array([0,0,0,1,1],bool)),(6,6))
        self.assertEqual(credit(np.ones(5),p>.6),(3,6))

    def test_matched_assignment(self):
        y=np.array([[0,1,0,0],[0,0,1,0],[0,0,1,0]],bool)
        x=np.arange(12).reshape(3,4)
        z=restricted(x,y)
        self.assertEqual(z['comparisons'],4)
        self.assertEqual(z['positions'],2)
        self.assertEqual(z['auc'],.5)
        self.assertEqual(z,restricted(x+np.array([1,100,200,5]),y))
