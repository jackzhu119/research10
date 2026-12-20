import unittest
import numpy as np
from predictive_order import Solution,Center,unique_centers,validation,select,frequency,reduce_empty,encode,decode

class Tests(unittest.TestCase):
    def test_no_reassignment(self):
        a=Center('own',np.eye(2,dtype=int));b=Center('H',-a.w)
        v=np.array([[0.,9.],[1.,0.],[3.,2.]])
        path=[Solution(1,[a],np.array([0,0,0]),None,[],0),
              Solution(2,[b,a],np.array([0,0,0]),None,[],0)]
        w=validation(path,v,unique_centers(path))
        np.testing.assert_array_equal(w,v)
        self.assertEqual(select(w),0)
        self.assertEqual(select(np.zeros((10,4))),0)
        path[1].assignment[0]=1
        good=validation(path,v,unique_centers(path))
        self.assertEqual(select(good),1)
        z=frequency(good,[1,1,2])
        np.testing.assert_array_equal(z,[0.,1.])
    def test_zero_and_unused(self):
        active,q=reduce_empty(['a','b','c'],np.array([[1.,0.,1.],[2.,3.,1.]]))
        self.assertEqual(active,['b','c'])
        np.testing.assert_array_equal(q.argmin(1),[0,1])
        f=[(Center('H',np.eye(2,dtype=int)),1.5)]
        self.assertEqual(encode(f),encode(decode(encode(f))))
    def test_rectangular_crosswalk(self):
        from order_evaluation import crosswalk,rand
        y=np.array(['A','B','B','A','B'])
        z=np.array([0,1,2,0,1])
        _,labels=crosswalk(y,z,3)
        self.assertEqual(list(labels),['A','B','-'])
        self.assertEqual(rand(np.array([[5]])),1.)
        self.assertEqual(rand(np.array([[2,3]])),0.)
