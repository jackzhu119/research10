from itertools import product,permutations
import unittest
import numpy as np
from scipy.special import softmax
from template_audit import pack,template,process,library_history,evaluate

class Template(unittest.TestCase):
    def test_mix(self):
        x=np.random.default_rng(1).normal(size=(6,3))
        choices=list(permutations(range(3)))
        full=np.array([a+b for a,b in product(choices,choices)])
        bank,w=pack(full[[0,1,1,13]],'empirical')
        all_bank=np.vstack([full,bank])
        prior=np.r_[np.ones(len(full))/len(full),w]/2
        z=process(x,(1,1,1),bank,w)
        for i in range(len(x)):
            obs=x[:i+1]
            post=softmax(np.log(prior)+obs[np.arange(i+1),all_bank[:,:i+1]].sum(1))
            np.testing.assert_allclose(np.exp(z['mixture'][i]),post@np.eye(3)[all_bank[:,i]])
            cut=process(obs,(1,1,1),bank,w)
            for k in z:np.testing.assert_allclose(cut[k],z[k][:i+1])
            alt=obs.copy();alt[i]*=-9
            before,_=template(bank,w,alt)
            np.testing.assert_allclose(before['past'],z['past'][:i+1])
    def test_bound(self):
        bank,w=pack(np.array([[1,0,0],[1,1,0],[1,0,0]]),'empirical')
        for i,row in enumerate(bank):
            v,n=library_history(bank,w,row,2)
            self.assertEqual(n,None)
            score=template(bank,w,np.eye(2)[row])[0]
            for s in score.values():
                m=evaluate(s,row,v)
                np.testing.assert_allclose(sum(m['upper']),-np.log(w[i]))
                self.assertEqual(m['forced'].sum(),2)
        self.assertEqual(library_history(bank,w,[1,0,1],2),(None,3))
