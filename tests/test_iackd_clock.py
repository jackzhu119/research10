import unittest
import numpy as np
from iackd_clock import associate,delta
from iackd_link import anchors,reciprocal,mutual

class ClockTest(unittest.TestCase):
    def test_not_order_join(self):
        e=[10,20,30,40]
        a=list(associate(e,[7,17,27],[12,32,32,44]))
        self.assertEqual(a,[(7,1,12,1,1,17),(17,1,-1,0,0,27),(27,1,32,2,1,40),(-1,0,44,1,1,-1)])
        with self.assertRaises(ValueError):list(associate([1,1],[],[]))
        self.assertEqual(list(associate([1],[],[2,3]))[0][2:5],(-1,2,2))
    def test_endpoints(self):
        self.assertEqual(delta(np.array([np.nan,4.,1.,np.nan])),(-3.,4.,1.))
        self.assertTrue(np.isnan(delta(np.array([1.]))[0]))
    def test_anchor_has_no_sign_or_clipping(self):
        x=np.array([-2.,1.,-3.,0.,200.,3.,7.])
        y=np.array([-9.6,4.8,-14.4,0,960.,-33.6,4.81])
        for a,b in ((y,x),(-y,x),(y,-x)):
            np.testing.assert_array_equal(anchors(a,b),[0,1,-1,-1,-1,6,-1])
    def test_bilateral_and_ties(self):
        x=[0,1,2,5,6,13];y=[0,1,3,5.5,9,13]
        np.testing.assert_array_equal(reciprocal(x,y),[0,1,-1,-1,-1,5])
        np.testing.assert_array_equal(mutual(np.array([[.2,.5],[.9,.5]])),[-1,0])
        np.testing.assert_array_equal(reciprocal([1.,2.],[]),[-1,-1])
        with self.assertRaises(ValueError):reciprocal([1],[float('nan')])
