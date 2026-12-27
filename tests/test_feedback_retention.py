import unittest
import numpy as np
from feedback_retention import pairs,auc


class NextSet(unittest.TestCase):
    def test_no_next_roles(self):
        g=np.repeat(np.arange(3),14)
        t=g*1500+np.tile(np.arange(14),3)*30
        x=np.r_[0:14,7:21,14:28]
        y=x==2
        ok=np.ones(len(y),bool)
        a=list(pairs(x,g,y,t,ok))
        self.assertEqual(len(a),2)
        self.assertEqual(len(a[0][1]),13)
        self.assertEqual(a[0][2].sum(),7)
        y[16]=True
        b=list(pairs(x,g,y,t,ok))
        for u,v in zip(a[0],b[0]):np.testing.assert_equal(u,v)
        self.assertEqual(len(b[1][1]),13)
        self.assertRaises(ValueError,list,pairs(x,g,y,np.arange(len(x)),ok))

    def test_score(self):
        y=np.array([False,True,False,True])
        self.assertEqual(auc(np.array([1.,1.,2.,3.]),y),.625)
        self.assertEqual(auc(np.ones(4),y),.5)
