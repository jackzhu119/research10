import unittest
import numpy as np
from contact import Contact
from contact_fast import batch

class Tests(unittest.TestCase):
    def test_censoring_and_order(self):
        a=Contact(dimension=1,cap=2)
        self.assertIsNone(a.push([0]))
        self.assertEqual(a.push([80]),1)
        with self.assertRaises(RuntimeError):a.push([0])
        b=batch(np.array([[0.],[0.],[0.],[80.]]),[1,3],cap=2)
        np.testing.assert_equal(b,[[-1,-1],[0,2]])
    def test_corner(self):
        q=[.375*150,.29*150]
        self.assertIsNone(Contact().push(q))
        self.assertEqual(Contact(geometry='square').push(q),1)
        self.assertEqual(Contact().push([0,-80]),4)
    def test_numerical_equivalence(self):
        rng=np.random.default_rng(84)
        for d in [1,2]:
            for kind in ['disk','square','wall']:
                n=rng.integers(1,180,200)
                raw=[rng.normal(0.,8.,size=(k,d)) for k in n]
                results=[]
                for x in raw:
                    m=Contact(dimension=d,geometry=kind)
                    for z in x:
                        r=m.push(z)
                        if r is not None:break
                    results.append([-1,-1] if r is None else [r,m.tick])
                fast=batch(np.concatenate(raw),n,geometry=kind)
                np.testing.assert_array_equal(fast,results)
    def test_future(self):
        left=np.array([[1.,1.],[100.,0.],[100.,100.]])
        x=left.copy();x[2]*=-1
        for z in [x,left[:2]]:
            np.testing.assert_array_equal(batch(z,[len(z)]),[[1,2]])
