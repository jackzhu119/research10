import unittest
from collections import Counter
from itertools import product,permutations
from math import factorial
from types import SimpleNamespace
import numpy as np
from appliance_native import overlap,comparison,all_positions
from appliance_segments import keys,diagonals,maximal
from appliance_collision import kernel
from appliance_shuffle import exchange,proposal,tickets,push,recover,first


class Shuffle(unittest.TestCase):
    def test_push(self):
        for k in range(3,7):
            for d in 'UFR':
                p=proposal(k,d)
                if d=='U':
                    self.assertEqual(set(p.values()),{1/factorial(k)})
                rows={}
                for b in range(1,k+1):
                    q=Counter({s:0. for s in p})
                    for s,v in p.items():
                        q[exchange(s,0,1) if s[0]==b else s]+=v
                    self.assertEqual(push(p,b),q)
                    rows[b]=q
                vals=recover(rows,{b:b for b in rows})
                np.testing.assert_allclose(list(vals.values()),list(p.values()),rtol=1e-13)
        with self.assertRaises(ValueError):recover({1:{},2:{}},{1:1,2:1})

    def test_integer(self):
        for k in (3,4):
            z=Counter()
            for v in product(range(k),repeat=k):
                a=list(range(1,k+1))
                for i,j in enumerate(v):a[i],a[j]=a[j],a[i]
                z[tuple(a)]+=1
            self.assertEqual(tickets(k,'F'),z)
            p=proposal(k,'F')
            for s in p:
                v=first(s)
                self.assertAlmostEqual(v['joint'],v['cue']+v['conditional'])
            for repair in ['reject','swap']:
                a,b=kernel(p,repair,3)
                exact=sum((p[x]*push(p,x[-1],repair)[y]*push(p,y[-1],repair)[z])**2
                        for x,y,z in product(p,repeat=3))
                self.assertAlmostEqual(a,exact);self.assertLess(a,b)

    def test_overlap(self):
        x=np.arange(150,dtype='<f4').reshape(-1,3)
        make=lambda z,key:SimpleNamespace(x=z,t=np.arange(len(z)),key=key)
        self.assertEqual(overlap(make(x,'a'),make(x[40:],'b'))[3:],[10,1,10,10,0])
        self.assertEqual(overlap(make(x[40:],'b'),make(x,'a'))[3],0)
        self.assertEqual(all_positions(x.tobytes(),x[21:23]),[21])
        s=comparison(np.array([0,0,2,3]),np.array([0,2,3,0]))
        self.assertEqual(s['offset'],1)
        self.assertEqual(s['disagreements'],3)

    def test_guaranteed_alignment(self):
        rng=np.random.default_rng(281)
        for l in [2,3,7]:
            for k in range(l):
                for q in range(l):
                    x=rng.integers(-400,400,(40,5),dtype=np.int32)
                    y=rng.normal(size=(50,5)).astype('f4')
                    width=2*l-1
                    y[q:q+width]=x[k:k+width]
                    a=diagonals([keys(x,l),keys(y,l)],l)
                    self.assertIn((0,1,q-k),a)
                    self.assertEqual(maximal(x,y,q-k,l),[(k,q,width,1)])
                    y[q,3]+=1
                    self.assertFalse(maximal(x,y,q-k,l))

class Increasing(unittest.TestCase):
    def test_rank_matching(self):
        from appliance_monotone import sign_key,paths,transfer
        rng=np.random.default_rng(2814)
        for l in [2,4,10]:
            m=2*l-1
            for k in range(l):
                for j in range(l):
                    x=rng.integers(-300,300,(80,9),dtype=np.int32)
                    y=rng.normal(size=(100,9))
                    y[j:j+m]=x[k:k+m].astype(float)**3
                    self.assertIn((0,1,j-k),diagonals([sign_key(x,l),sign_key(y,l)],l))
                    parts=list(paths(x,y,j-k,l))
                    self.assertTrue(any(p<=k and p+n>=k+m for p,_,n in parts))
                    self.assertEqual(transfer(x[k:k+m],y[j:j+m]),'strict')
        x=np.array([[1,3],[2,5],[1,4]])
        y=np.array([[1,3],[3,5],[2,4]])
        self.assertEqual(transfer(x,y),'inconsistent')
        self.assertEqual(list(paths(x,y,0,2)),[(0,0,3)])

    def test_roundtrip(self):
        from appliance_monotone import bounds,shortest_decimal,transfer
        x=np.arange(-280,280,dtype='f4').reshape(-1,4)
        y=(x.astype(float)*.04883).astype('f4')
        a,b=bounds(x,y)
        self.assertLess(a,.04883);self.assertGreater(b,.04883)
        self.assertEqual(shortest_decimal(a,b),.04883)
        self.assertEqual(transfer(x,y),'forward')
        self.assertEqual(transfer(y,x),'backward')
        self.assertEqual(transfer(y,y),'identical')
        with self.assertRaises(ValueError):bounds(x,-y)
