import unittest
import numpy as np
import pandas as pd
from mixed_forecast import bundle,compress,ROOT,calculate,STEP

class Tests(unittest.TestCase):
    def test_removing_metadata(self):
        t=pd.read_csv(ROOT/'results/S78/weights.csv')
        u=t[t.case=='combined'].copy()
        u['matched']='no metadata'
        u['signed_match']=False
        self.assertEqual(compress(u),bundle())
    def test_no_actual_or_study(self):
        rng=np.random.default_rng(79)
        a=rng.lognormal(size=(75,STEP+151,6))
        keys=('mystery',81,1,1)
        n=rng.integers(30,151,75)
        y=np.resize(np.arange(1,5),75)
        def call(k,u):return calculate(((k,a,y,u,n,25),bundle()))[-1]
        p=call(keys,y)
        r=call(('unknown',81,21,8),np.zeros(75))
        for b,c in zip(p,r,strict=True):
            pd.testing.assert_frame_equal(b[0],c[0])
            for i in range(1,4):np.testing.assert_array_equal(b[i],c[i])
