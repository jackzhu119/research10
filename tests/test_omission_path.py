from itertools import combinations
import unittest
import numpy as np
from omission_path import energy,contrast,retain,solve


class MultiGapTests(unittest.TestCase):
    def test_exact_search(self):
        rng=np.random.default_rng(200)
        for n in range(4,12):
            times=np.cumsum(rng.integers(1,8,size=(19,n)),axis=1)
            times[0]=np.arange(n)
            for k in range(1,min(5,n-1)):
                y=np.zeros((len(list(combinations(range(1,n-1),k))),n),int)
                for j,idx in enumerate(combinations(range(1,n-1),k)):y[j,list(idx)]=1
                d=np.diff(times,axis=1)
                unit=np.median(d,axis=1)
                lag=1+3*(y[:,:-1]+y[:,1:])
                costs=(((d[:,None,:]-unit[:,None,None]*lag)**2).sum(2)/unit[:,None]**2)
                q=energy(times,k)
                for i in range(n):
                    for a in range(2):
                        exact=costs[:,y[:,i]==a].min(axis=1,initial=np.inf)
                        np.testing.assert_allclose(q[:,i,a],exact,rtol=1e-13,atol=1e-13)

    def test_decoding_and_unit_change(self):
        rng=np.random.default_rng(170)
        y=np.zeros((200,100),bool)
        for v in y:v[10+np.sort(rng.choice(62,4,replace=False))+6*np.arange(4)]=True
        y[0]=False;y[0,[10,17,25,33]]=True
        keep=np.stack([retain(v)for v in y])
        t=np.broadcast_to(np.arange(100),y.shape)[keep].reshape(200,76)
        a=contrast(t)
        np.testing.assert_array_equal(a>0,y[keep].reshape(200,76))
        np.testing.assert_allclose(a,contrast(141+t*51),atol=1.e-12)
        group=np.repeat(np.arange(len(y)),76)
        p=rng.permutation(len(group))
        b,ok=solve(group[p],t.ravel()[p],76,4)
        self.assertTrue(ok.all())
        np.testing.assert_array_equal(b[np.argsort(p)],a.ravel())

    def test_violations(self):
        for flag in [(0,9),(3,37),(11,16),(28,36)]:
            y=np.zeros(40,bool);y[list(flag)]=True
            with self.assertRaises(ValueError):retain(y)
        with self.assertRaises(ValueError):energy(np.array([[1,1,5]]),1)
        s,u=solve(np.arange(10),np.zeros(10),4,1)
        self.assertFalse(u.any());self.assertTrue((s==0).all())
