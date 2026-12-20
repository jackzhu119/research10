import unittest
import pandas as pd
import numpy as np
from state_transfer import evaluate,substitute

class TestState(unittest.TestCase):
    def test_positive_scale_invariance(self):
        rng=np.random.default_rng(12561)
        x,mu,sd,g,b=rng.normal(size=(5,20,2))
        g=np.exp(g);sd=np.exp(sd)
        n=np.arange(1,21)[:,None]
        p,q,k=substitute(x,n,mu,sd,g,b)
        pp,qq,kk=substitute(x,n,mu,sd,g*5,b*5)
        np.testing.assert_allclose(p*5,pp)
        np.testing.assert_allclose(q,qq)
        self.assertTrue(k.all() and kk.all())
    def test_no_current_or_gap(self):
        n=6
        d=pd.DataFrame(dict(dataset='Wang',person=1,visit=1,block=1,slot=np.arange(n),
                           n=[9,4,10,9,11,4],cmd=[1,2,3,4,4,1],edge=[0,1,1,1,2,1],eligible=[1,0,1,1,1,0])).astype({'eligible':bool})
        x=np.zeros((n,3,2));x[:,0,0]=1;x[:,2]=1
        fits=np.zeros((n,2,2));fits[:,0]=1;fits[~d.eligible]=np.nan
        fits[3,1,0]=-4;fits[4,0,1]=0
        z=evaluate(d,x,fits)
        self.assertEqual(z.previous.tolist()[1],100)
        self.assertTrue(z.previous.isna()[2] and z.zero.isna()[4])
        self.assertEqual(z.current.tolist()[3],0)
        self.assertEqual(z.previous.tolist()[3],100)
        self.assertEqual(z.previous.tolist()[4],100)
        self.assertTrue(z.following.isna().iloc[-1])
        fits[3,1,0]=4
        z2=evaluate(d,x,fits)
        self.assertEqual(z.previous[3],z2.previous[3])
        self.assertNotEqual(z.previous[4],z2.previous[4])
