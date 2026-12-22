import unittest
import pandas as pd
import numpy as np
from sitstand import markers,order

def toy():
    code=[];idx=[];t=0
    for i in range(240):
        active=i%120>=90;u=1+(i%2)+2*(i//120)
        a=[201,202,203,u];steps=[0,1000,1500,1750]
        if active and i%2==0:
            a.append(u+100);steps.append(2750)
        a.append(200);steps.append(3000 if not active or i%2==0 else 5500)
        code+=a;idx.extend(t+np.array(steps));t+=6000
    return pd.DataFrame(dict(value=code,sample=idx))

class SitStandTests(unittest.TestCase):
    def test_scheduled(self):
        v=markers(toy()).assign(person=1);s=order(v)
        self.assertEqual(len(s),60)
        self.assertEqual(s.correct.sum(),30)
        self.assertEqual(s.at_half.mean(),.75)
        self.assertEqual(s.duration.mean(),4.)
        self.assertEqual(s.elapsed[s.unresolved].mean(),15.)
        self.assertEqual(s.by15.mean(),9.5)
    def test_reject_bad_state(self):
        d=toy();d.loc[1,'value']=203
        with self.assertRaises(ValueError):markers(d)
    def test_error_visible(self):
        d=toy();d.loc[d.value==101,'value']=102
        self.assertEqual(order(markers(d).assign(person=1)).wrong.sum(),15)
