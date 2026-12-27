"""Synthetic paired-design validation. No patient, source or target files required."""
import unittest
from types import SimpleNamespace
import numpy as np
from observer_specificity import log_clock,scores,arranged,winner
from marker_inference import metrics

class Stream(unittest.TestCase):
    def test_unseen(self):
        x=np.arange(48).reshape(4,12)%7;y=x==3
        t=np.r_[x*2,x+7]
        for h in (True,False):
            np.testing.assert_allclose(log_clock(x,y,t,h),log_clock(x,y,t,h,True),atol=1e-12)

    def test_independence(self):
        n=120
        rng=np.random.default_rng(455)
        Y=np.zeros((n,12),int)
        for j in range(2):Y[np.arange(n),6*j+rng.integers(0,6,n)]=1
        z=rng.normal(size=(n,2,12,2))
        D=rng.integers(75,92,size=(n,12))+Y*5
        post=np.repeat(Y[:,None,:,None],2,axis=1)*1.3+z
        a=SimpleNamespace(pair=np.repeat(np.arange(6),20),session=np.tile([1,2],60),post=post,
            lag=np.stack([D,D,D,D*0],axis=1),role=Y,D=D,source=np.arange(n),has_stop=np.ones(n,bool))
        w=np.array([.7,.3])
        p,cf,_=scores(a,w);mask=a.pair==2
        a.role[mask]=1-a.role[mask]
        q,cr,_=scores(a,w)
        np.testing.assert_array_equal(cf[cf.group==2].values,cr[cr.group==2].values)
        for name in p:np.testing.assert_array_equal(p[name][mask],q[name][mask])
        a.role[mask]=1-a.role[mask]
        before,_=arranged(a,w)
        a.post[np.arange(n),2-a.session]=rng.normal(size=(n,12,2))
        after,_=arranged(a,w)
        np.testing.assert_array_equal(before[:,0],after[:,0])
        self.assertTrue(np.any(before[:,1]!=after[:,1]))
        q,cr,_=scores(a,w)
        for name in p:np.testing.assert_array_equal(p[name][:,0],q[name][:,0])
        for j in [0,1]:
            for m in ('explicit','hidden'):
                y=Y.astype(bool)
                u=metrics(p[m+'_all_neutral'][:,j],y)
                v=metrics(p['erp'][:,j],y)
                for k in u:np.testing.assert_array_equal(u[k],v[k])
                np.testing.assert_array_equal(winner(p['erp'][:,j]),winner(p[m+'_neutral'][:,j]))

    def test_metric_specific_neutral(self):
        v=np.array([[1.,0.,0.,0.,0.,0.]*2])
        c=np.array([[5.]*6+[-5.]*6])
        y=v.astype(bool)
        np.testing.assert_array_equal(winner(v),winner(v+c))
        self.assertGreater(metrics(v,y)['auc'][0],metrics(v+c,y)['auc'][0])
        np.testing.assert_array_equal(metrics(v,y)['auc'],metrics(v+c.mean(),y)['auc'])

if __name__=='__main__':unittest.main()
