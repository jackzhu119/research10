import unittest
import numpy as np
from itertools import permutations
from path_forecast import online,audit,conditional
from path_budget import account

class Forecast(unittest.TestCase):
    def test_censored(self):
        rng=np.random.default_rng(193)
        for n in [(1,1,1),(2,2),(2,2,2),(2,1,2)]:
            bank=np.asarray(sorted(set(permutations(np.repeat(np.arange(len(n)),n)))))
            library=bank[[0,0,2,-1]]
            x=rng.normal(size=(2,sum(n),len(n)))
            result=online(x,n,library)
            for j in range(1,sum(n)+1):
                partial=online(x[:,:j],n,library)
                for k,s in result.items():
                    for e in ['slot','past','now','F','unary']:
                        np.testing.assert_allclose(s[e][:,:j],partial[k][e])
            for index in [0,1]:
                y=bank[index]
                law=conditional(y,n,library)
                self.assertEqual('library' in law,index==0)
                for key,prior in law.items():
                    q=audit(y,x[0],{k:v[0] for k,v in result[key].items()},prior)
                    sched=np.stack([np.all(bank==t,axis=1) for t in library]).mean(0)
                    flat=np.ones(len(bank))/len(bank)
                    w={'quota':flat,'mixture':.5*(sched+flat),'library':sched}[key]
                    support=w>0
                    a=bank[support]
                    S=np.exp(x[0,np.arange(sum(n)),a])
                    r=account(a,w[support],S,index)
                    # account uses each slot marginal, the new metric uses a uniform baseline.
                    r[:2]+=np.log(len(n)*(w[:,None]*(bank==y)).sum(0))
                    for i,f in enumerate(['total','old','current','skip','choice','history','current','surprisal']):
                        if f!='skip':np.testing.assert_allclose(r[i],q[f],atol=1.e-10)
    def test_true_mass(self):
        bank=np.array([[0,1],[1,0],[1,0]])
        for y in bank:
            d=conditional(y,(1,1),bank)
            self.assertAlmostEqual(np.exp(d['mixture'][0,0]),5/12)
            self.assertAlmostEqual(d['mixture'][1,y[1]],0.)
