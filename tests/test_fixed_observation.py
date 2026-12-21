from itertools import product
import unittest
import numpy as np
from fixed_observation import tracks,constrain,direct,level_sets,accept,exercise
from pair_graph import graph
from native_signal import simulate

class TestObservation(unittest.TestCase):
    def test_literal(self):
        rng=np.random.default_rng(130)
        for n,L in ((10,15),(5,8),(4,4),(5,10)):
            M=6
            x=rng.normal(size=(2*M,n));p=x.reshape(M,2,n)
            rows=graph([n]*M,L);images=level_sets(M,p,L,rows)
            truth=np.array([0,0,1,0,1,1])
            y=lambda z:np.column_stack([z,1-z]).ravel()
            q,u,v=tracks(x,direct(x,y(truth),L))
            keep,info=constrain(M,images,q,u,v)
            counts=np.zeros(4,int)
            for z in product(range(2),repeat=M-1):
                k=np.array([0]+list(z))
                display,edge,tick=tracks(x,direct(x,y(k),L))
                expected=np.ones(4,bool)
                for j in rows:
                    i=2*j+1
                    expected&=accept(display[i][None,:],np.array([edge[i]]),np.array([tick[i]]),q[i],u[i],v[i])[:,0]
                counts+=expected
            np.testing.assert_array_equal(counts,info[:,0])
    def test_contact(self):
        x=np.random.default_rng(313).normal(size=(200,100))
        t=np.random.default_rng(314).normal(size=(200,2));t[:,1]=np.abs(t[:,1])+.1
        z,k,r=tracks(x,t)
        for a,b,u,v in zip(x,t,k,r,strict=True):
            self.assertEqual(simulate(a[:,None],b[None,:],100),(u,v))
    def test_no_afferent(self):
        rng=np.random.default_rng(5)
        x=rng.normal(size=(20,10))
        meta,rows=exercise(x,33,4,rng)
        self.assertEqual(meta['closed'],0)
        self.assertTrue(all(t['excluded']==0 for t in rows))
