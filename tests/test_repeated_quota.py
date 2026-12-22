import unittest
import numpy as np
from repeated_quota import predictions
from quota import infer,normalize

class RepeatedCheck(unittest.TestCase):
    def test_uniform_quotas(self):
        rng=np.random.default_rng(4111)
        for n in [(3,3),(2,2,2),(3,3,3,3)]:
            r=rng.normal(size=(sum(n),len(n)))
            H=rng.normal(size=(len(n),len(n)));G=H@H.T
            for old in [True,False]:
                s,_,_=predictions(r,G,.6,n,old)
                for j in range(len(r)):
                    offset=0 if not j or not old else r[:j].mean(0)
                    applied=.6*(r[:j+1]-offset-.5*np.diag(G))
                    np.testing.assert_allclose(s['quota'][j],infer(applied[None],n)['prefix'][0,-1])
                    np.testing.assert_allclose(s['unary'][j],normalize(applied[-1]))
                    r1=r.copy();r1[j+1:]*=-3
                    st,_,_=predictions(r1,G,.6,n,old)
                    for key in s:np.testing.assert_allclose(s[key][:j+1],st[key][:j+1])
