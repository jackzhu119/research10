import unittest
import numpy as np
from reciprocal_board import plan,evaluate


class Reversal(unittest.TestCase):
    def setUp(self):
        g=np.arange(36)
        a=np.vstack([np.equal.outer(np.arange(6),g//6),np.equal.outer(np.arange(6),g%6)])
        self.v=np.broadcast_to(a,(2,12,36)).copy()
        self.y=np.array([0,35])
        self.t=np.tile(np.arange(12),(2,1))
        self.z=np.zeros((2,12))
        self.z[0,[1,7]]=1
        self.z[1,[4,10]]=1

    def test_reciprocal_controls(self):
        (_,_,four),=plan(self.v,self.t,self.y)
        self.assertEqual(len(four[2][0]),2)
        self.assertEqual(len(four[2][1]),2)
        out=list(evaluate(self.v,self.t,self.y,self.z,self.z))
        use=[v for v in out if v[2]=='flash']
        self.assertEqual(len(use),2)
        for i,h,k,b,u,r in use:
            self.assertEqual(r['n'],4)
            self.assertEqual(r['probability'],1)
            self.assertEqual(r['mean'],2)

    def test_invariant(self):
        a=self.v.copy();self.y[1]=5
        z=self.z+np.arange(12)*7+np.array([2,-8])[:,None]
        g=list(evaluate(a,self.t,self.y,self.z,self.z))
        self.assertTrue(any(v[2]=='candidate_fixed'for v in g))
        self.assertEqual(g,list(evaluate(a,self.t,self.y,z,z)))
        for i in range(2):
            z[i,a[i,:,self.y[i]]]+=101
        self.assertEqual(g,list(evaluate(a,self.t,self.y,z,z)))

    def test_skip(self):
        (_,_,q),=plan(self.v,self.t*np.array([1,-1])[:,None],self.y)
        self.assertFalse(len(q[2][0]))
        self.assertFalse(list(plan(self.v,self.t,np.array([0,0]))))
        with self.assertRaises(ValueError):list(plan(self.v,self.t*0,self.y))
