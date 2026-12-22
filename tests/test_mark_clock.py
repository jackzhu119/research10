import unittest
import numpy as np
import pandas as pd
from scipy.special import log_softmax
from mark_clock import log_mass,BINS,run_scores,fit_one,onset
from mark_assess import grade
class FixedTest(unittest.TestCase):
    def test_boundary(self):
        h=pd.DataFrame(dict(cue=500,fs=250,move=[624.999,625,625.3,750,750.5]))
        np.testing.assert_equal(onset(h),[0,1,1,2,2])
    def test_no_crossing(self):
        g=np.random.default_rng(30)
        x=g.normal(size=(80,BINS,6));u=x[:40].copy();y=np.arange(40)%4
        for k in range(3):
            q,e=run_scores(x[:40],3+np.arange(40)%10,y,u,k)
            self.assertFalse(any(e))
            v=u.copy();v[:,8:]+=1.e5
            b,_=run_scores(x[:40],3+np.arange(40)%10,y,v,k)
            for a,c in zip(q,b):np.testing.assert_equal(a[:,:8+k],c[:,:8+k])
    def test_training_mask(self):
        u=pd.DataFrame(dict(y=np.arange(40)%4,cue=1,fs=250,move=1+125*(np.arange(40)%8),trial=np.arange(40)%8+1,previous=-1))
        g=np.random.default_rng(24)
        h=g.normal(size=(40,4,6))
        a=g.normal(size=(40,BINS,5));z=g.normal(size=(40,BINS,4,5))
        v=u.copy();v.loc[28:,'move']=-50;v.loc[28:,'y']=12
        for group in ['mark','risk','time']:
            f=lambda d:fit_one(d,h,a if group=='time'else z,np.arange(28),np.arange(28,40),group,'HQAKC')[0]
            np.testing.assert_equal(f(u),f(v))
    def test_mass(self):
        n=10;v=pd.DataFrame(dict(cue=1,fs=250,move=np.arange(n)*125+1,y=np.arange(n)%4))
        g=np.random.default_rng(24)
        a,b=[log_softmax(g.normal(size=(n,BINS,3,j)),axis=-1)for j in [2,4]]
        p,q=log_mass(a,b)
        np.testing.assert_allclose(np.exp(p).sum((1,3))+np.exp(q),1)
        x=grade(v,a,b,b)[1]
        for i in range(n):
            z=np.exp(b[i,i,:,i%4])*np.prod(np.exp(a[i,:i,:,0]),axis=0)*np.exp(a[i,i,:,1])
            np.testing.assert_allclose(np.exp(x['total'][i]),z)
        for i in range(n):
            a[i,i+1:]=np.log(.5);b[i,i+1:]=np.log(.25)
        y=grade(v,a,b,b)[1]
        for key in x:np.testing.assert_allclose(x[key],y[key])
if __name__=='__main__':unittest.main()
