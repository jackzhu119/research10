import unittest,pandas as pd,numpy as np
from iackd_beta import factorial
from iackd_eye import auc,calibrated
from iackd_past import past

class FactorTest(unittest.TestCase):
    def test_auc(self):
        self.assertEqual(auc([1,-1,1,-1],[3,2,2,1]),.875)
        self.assertTrue(np.isnan(auc([1,1],[2,3])))
        self.assertEqual(auc([-1,1],[0,0]),.5)
    def test_factorial_contrasts(self):
        q=[]
        for h in [-1,1]:
            for s in [-1,1]:
                for c in [-1,1]:
                    q+=[dict(person=1,hand=str(h),run=1,side=h,ds=s,dc=c,action=s*c,
                            beta_A=8*h+2*s+3*s*c+c,beta_R=0)]*(1+(h==s))
        d=factorial(pd.DataFrame(q),'active_late','beta').iloc[0]
        np.testing.assert_allclose([d.hand_proj,d.screen,d.color,d.palm,d.ba],[8,2,1,3,1])
    def test_strict_past_and_gaps(self):
        t=pd.DataFrame(dict(person=1,run=2,hand='left',lm_trial=[0,1,2,3,5,6,7],
             ds=[-1,1,-1,1,1,-1,1],action=[-1]*7,vote=[-1,1,-1,1,-1,-1,1],target=[-1]*7,
             pre=[0,2,4,6,10,12,14],tick=[1,3,5,7,11,13,15]))
        v=past(t)
        self.assertEqual(v[v.method=='sum'].trial.tolist(),[1,2,3])
        self.assertEqual(v[v.method=='previous'].trial.tolist(),[1,2,3,6,7])
        t.loc[3,'vote']=-1
        pd.testing.assert_frame_equal(past(t),v)
    def test_calibration_uses_no_later_sign(self):
        d=pd.DataFrame(dict(run=[1,1,1,1,2,2],hand=['left','left','right','right','left','right'],
                    dc=1,ds=[1,-1,1,-1,-1,1],amp0=[-1,1,-1,1,-100,100]))
        p,n=calibrated(d,'amp0')
        self.assertEqual(p.vote.tolist(),[1,-1])
        self.assertEqual(n,4)
