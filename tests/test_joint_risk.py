import unittest
import numpy as np
from joint_risk import predict,measure,audit_counts
from choice_score import metrics
from quota import infer
from translation import center_prefix
from joint_proof import explicit

class TestRisk(unittest.TestCase):
    def test_symmetric_schedule(self):
        rng=np.random.default_rng(180)
        for k in [2,3,4,5]:
            n=(1,)*k
            x=rng.normal(size=(8,k,k))
            q=predict(x,n)
            np.testing.assert_allclose(q['quota'],infer(x,n)['prefix'],atol=1e-11)
            np.testing.assert_allclose(q['joint'][:,0],q['unary'][:,0],atol=1e-11)
            np.testing.assert_allclose(q['joint'][:,-1],q['quota'][:,-1],atol=1e-11)
            y=np.concatenate([rng.permutation(k) for _ in x])
            d=q['joint'].reshape(-1,k)
            t=measure(y,d,n);v=metrics(y,d)
            for key in ['total','choice']:np.testing.assert_allclose(t[key],v[key],atol=1e-10)
            if k==2:np.testing.assert_allclose(q['quota'],q['joint'],atol=1e-11)
    def test_causality(self):
        rng=np.random.default_rng(98);n=(3,1,4)
        x=rng.normal(size=(5,8,3))
        a=predict(x,n);b=predict(x[:,:4],n)
        for k in a:np.testing.assert_allclose(a[k][:,:4],b[k],atol=1e-11)
    def test_centering(self):
        rng=np.random.default_rng(179);r=rng.normal(size=(12,3));g=np.eye(3)
        avg=np.vstack([np.zeros(3),r.cumsum(0)[:-1]/np.arange(1,len(r))[:,None]])
        a=predict((r-.5).reshape(-1,3,3),(1,1,1),avg.reshape(-1,3,3))
        u,v=center_prefix(r,g,'previous')
        np.testing.assert_allclose(a['quota'].reshape(-1,3),v,atol=1e-10)
    def test_unequal(self):
        explicit((2,1,1))
        with self.assertRaises(ValueError):audit_counts([0,1,2,2],(2,1,1))
