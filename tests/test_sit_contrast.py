import unittest
import numpy as np
from sit_contrast import logistic,concordance

class Contrasts(unittest.TestCase):
    def test_gain(self):
        r=np.random.default_rng(203)
        a=r.normal(size=(40,2))
        y=(a[:,1]>a[:,0]).astype(int)
        w,b=logistic(a,y)
        v=a*np.array([2,4])+7
        f,g=logistic(v,y)
        np.testing.assert_allclose(a@w+b,v@f+g,atol=1.e-8)
        np.testing.assert_allclose(a[:,1]-a[:,0],(a[:,1]+3)-(a[:,0]+3),atol=1.e-12)
    def test_times(self):
        self.assertEqual(concordance([5.,3.,10.],[4,np.inf,3]),1.)
        self.assertEqual(concordance([0,1,1],[4,3,4]),.75)
        self.assertEqual(concordance([0,1,2],[3,4,np.inf]),0.)
