import numpy as np
import pandas as pd
import unittest
from fixed_sitstand import extract,predict

class FixedSitTests(unittest.TestCase):
    def test_no_later_data(self):
        a=np.random.default_rng(201).normal(size=(17,2600))
        b=extract(a,[350,1438],500)
        a[:,1938:]=1.e8
        np.testing.assert_array_equal(b,extract(a,[350,1438],500))
    def test_no_test_label(self):
        rng=np.random.default_rng(202)
        a=rng.normal(size=(40,4,4))
        c=a@a.transpose(0,2,1)+np.eye(4)
        e=pd.DataFrame(dict(phase=(['offline']*12+['online']*8)*2,posture=np.arange(40)//20,motor=np.arange(40)%2))
        z=predict(c,e)[0]
        e.loc[e.phase=='online','motor']=-1
        np.testing.assert_array_equal(z,predict(c,e)[0])
        c[-1]=np.eye(4)
        np.testing.assert_allclose(z[:-1],predict(c,e)[0][:-1])
