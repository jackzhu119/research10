import unittest
from observed_tests import grade,certificates,tilt
import numpy as np
import pandas as pd

class CurrentObservableTests(unittest.TestCase):
    def test_posteriors(self):
        for p in [.01,.6,.92]:
            self.assertAlmostEqual(tilt(.5,p),p)
            self.assertLess(tilt(.2,p),p)
    def test_no_history(self):
        x=pd.DataFrame(dict(person=1,posture=0,slot=np.arange(6),y=[1,1,0,1,0,0],action=[1,1,1,-1,1,-1],
                         lag=[0,-1,-1,-1,1,-1],pre=[-1,1,1,1,1,-1],time=[380,105,311,np.inf,382,383]))
        s=grade(x.iloc[:0],x)
        np.testing.assert_array_equal(s[['action','pre','time','joint']],0.)
        a=grade(x,x.assign(person=2))
        self.assertTrue(np.isfinite(a.joint).all())
        with self.assertRaises(ValueError):certificates(x,x,250)
