from collections import Counter
from itertools import permutations
from fractions import Fraction
import numpy as np
import unittest
from tie_audit import credits,audit,distribution,moments,sharp


class Tie(unittest.TestCase):
    def check(self,w,y):
        n,k=w.shape
        raw=[]
        for order in permutations(range(k)):
            pred=np.array(order)[np.argmax(w[:,order],axis=1)]
            raw.append(int(sum(pred==y)))
        avg=Fraction(sum(raw),len(raw))
        var=sum((x-avg)**2 for x in raw)/len(raw)
        m,_,v=moments(w,y)
        self.assertEqual(m,avg)
        self.assertEqual(var,v)
        self.assertEqual(sharp(w,y),(min(raw),max(raw)))
        h=distribution(w,y)
        if h is not None:
            self.assertEqual(set(h),set(raw))
            for a,b in Counter(raw).items():
                self.assertEqual(Fraction(b,len(raw)),Fraction(h[a],sum(h.values())))
        r=credits(w,y)
        self.assertAlmostEqual(r['fractional'].sum(),float(avg))
        self.assertEqual(r['first'].sum(),raw[0])
        self.assertEqual(r['last'].sum(),raw[-1])

    def test_general(self):
        r=np.random.default_rng(600)
        for k in range(2,7):
            for m in [2,7,13,30]:
                w=r.integers(0,2,size=(m,k))
                w[np.arange(m),r.integers(k,size=m)]=1
                self.check(w,r.integers(k,size=m))

    def test_identical(self):
        w=np.array([[1,1,0,0],[0,0,1,1],[1,1,0,0],[0,0,0,1],[1,1,0,0]])
        self.check(w,np.array([0,3,0,0,1]))
        self.check(w,np.array([2,2,3,3,2]))
        u=np.ones((20,2),int)
        self.assertEqual(moments(u,np.zeros(20,int)),(10,5,100))
        self.assertEqual(moments(u,np.arange(20)%2),(10,5,0))
        self.assertEqual(audit(u,np.arange(20)%2)['distribution_fixed'],{10:2})

    def test_fail(self):
        for s,k in [([[0,0]],[1]),([[2,1]],[0]),([[1,0]],[2]),([[1,1]],[.5])]:
            with self.assertRaises(ValueError):audit(s,k)
