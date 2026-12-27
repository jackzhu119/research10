"""Portable package tests require only NumPy and the included tools."""
import unittest
import json
import numpy as np
from bci_audit import (grouped_trace,demo,hidden,trace,top,prepare,project,replay,audit,scorecheck)
from sequence_audit import experiment
from conditional_choices import evaluate

class Audit(unittest.TestCase):
    def test_coverage(self):
        for mode in ('crossed','coupled'):
            a=experiment(33,20,4,scheme=mode,alpha=1.)
            s=np.eye(4)[a.order[:,0]]
            d=evaluate(s,a.cue,a.family,np.zeros(len(s),int),ticks=a.ticks)
            for v in d.values():
                self.assertAlmostEqual(v['excess'],0)
                self.assertEqual(v['varying']>0,mode=='crossed')
                self.assertAlmostEqual(v['hit'],.25 if mode=='crossed'else 1.)

    def test_demo(self):
        d=demo()
        json.dumps(d,allow_nan=False)
        for name,row in d['synthetic_only'].items():
            for key in ('first','hidden','clock_noise'):
                self.assertAlmostEqual(row[key]['unit_mean'],1. if name=='coupled'else .25)
            self.assertEqual(row['independent_noise']['unit_mean'],.25)
            self.assertEqual(row['additive']['choice_neutral']['changed_top'],0)
            self.assertEqual(row['additive']['event_neutral']['changed_auc'],0)

    def test_projection(self):
        rng=np.random.default_rng(47)
        for n,k in [(12,36),(21,8),(10,2),(11,11)]:
            for _ in range(4):
                R=rng.integers(0,2,(n,k))
                R[:,-1]=R[:,0]  # duplicated alternatives and rank deficiency
                x=rng.normal(size=n)
                a=project(x,R)
                np.testing.assert_allclose(R.T@a,(R.T@a).mean(),atol=1e-11)
                np.testing.assert_allclose(project(a,R),a,atol=1e-11)
                # Orthogonal residual to every admissible perturbation.
                b=project(rng.normal(size=n),R)
                self.assertAlmostEqual((x-a)@b,0.,places=10)
                self.assertLessEqual(np.linalg.norm(x-a),np.linalg.norm(x-b)+1.e-12)
                p=rng.permutation(n)
                np.testing.assert_allclose(project(x[p],R[p]),a[p],atol=1.e-11)
                np.testing.assert_allclose(project(x),x.mean())
        with self.assertRaises(ValueError):project([1.,2.],np.eye(3))
        with self.assertRaises(ValueError):project([np.nan,2.],np.eye(2))

    def test_routing(self):
        k=np.arange(12)[:,None];q=np.arange(36)
        R=(k==q//6)|(k==6+q%6)
        v=np.random.default_rng(1).normal(size=12)
        np.testing.assert_allclose(project(v,R),np.repeat(v.reshape(2,6).mean(1),6))
        E=np.tile([1,0,0,0,0,0],(5,2))
        C=np.tile([2.]*6+[-2.]*6,(5,1))
        d=scorecheck(E,C,np.tile(R,(5,1,1)),np.zeros(5,int),np.arange(5))
        self.assertEqual(d['choice_neutral']['changed_top'],0)
        self.assertEqual(d['choice_neutral']['changed_auc'],5)
        self.assertEqual(d['event_neutral']['changed_auc'],0)

    def test_sign(self):
        rng=np.random.default_rng(1)
        t=np.array([70,0,140,800])
        for k in (1,8,16,19,32):
            x=replay(t,170,k,rng)
            np.testing.assert_array_equal(trace(x),[[0,70],[1,70],[0,0],[1,0]])
            x+=rng.normal(size=(4,1,k))
            np.testing.assert_array_equal(trace(x),[[0,70],[1,70],[0,0],[1,0]])
            np.testing.assert_array_equal(trace(x*0),np.tile([1,0],(4,1)))
        with self.assertRaises(ValueError):trace(x[:,:,:2])
        with self.assertRaises(ValueError):replay([1,1,2],60,16,rng)
        with self.assertRaises(ValueError):replay([0,-1,2],60,16,rng)

    def test_holdout_and_order(self):
        rng=np.random.default_rng(47)
        n=36
        R=np.tile(np.eye(3),(n,4,1))
        person=np.repeat(np.arange(6),6)
        y=rng.integers(0,3,n)
        T=rng.integers(1,24,(n,12,2))
        T[:,:,0]%=2
        out=hidden(T,R,y,person)
        p=rng.random(T.shape[:2]).argsort(1)[:,:,None]
        np.testing.assert_allclose(out,hidden(np.take_along_axis(T,p,axis=1),np.take_along_axis(R,p,axis=1),y,person),atol=1e-9)
        z=person==2
        y[z]=(y[z]+1)%3
        np.testing.assert_allclose(out[z],hidden(T,R,y,person)[z],atol=1e-9)
        with self.assertRaises(ValueError):prepare(R,y,person,np.arange(n))
        with self.assertRaises(ValueError):prepare(R,y,np.zeros(n,int))
        with self.assertRaises(ValueError):prepare(R,y+3,person)
        R[0,0]=0.
        with self.assertRaises(ValueError):prepare(R,y,person)

    def test_group(self):
        rng=np.random.default_rng(12)
        x=replay(np.arange(6)*70,180,16,rng)
        s=np.repeat([0,1],3)
        p=rng.permutation(6)
        m=grouped_trace(x[p],s[p])[p.argsort()]
        np.testing.assert_array_equal(m,[[1,70],[0,70],[0,0]]*2)
        with self.assertRaises(ValueError):grouped_trace(x,np.arange(6))

    def test_empty_and_ties(self):
        np.testing.assert_allclose(top(np.zeros((4,6))),1/6)
        with self.assertRaises(ValueError):top(np.empty((0,12)))
        with self.assertRaises(ValueError):trace(np.full((2,10,8),np.inf))
        with self.assertRaises(ValueError):trace(np.zeros((1,12,8)))

if __name__=='__main__':unittest.main()
