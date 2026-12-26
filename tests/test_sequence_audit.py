import sys
import unittest
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'src'),str(root/'audit')]
from sequence_audit import (audit_crossed,experiment,bounds,uniform_value,isolated_split,invariant_readout)
from position_washout import uniform_bounds,rotated
from marker_masks import neighborhood,pmf
from mask_forensics import exact
from masked_eeg import evidence
from refit_scripts import query,predict_indices,score
from paired_scripts import compare
from script_transfer import adjust
from candidate_mixing import cross,transform,matrix,forms,covariance,key_matrix,margins
from noise_pretraining import directed
from antisymmetric_lag import split
from timing_transfer import groups,support
from household_controls import balanced,first_axis,prefix


class Audit(unittest.TestCase):
    def test_assignment(self):
        for k in (4,6,12):
            a=experiment(3,11,k,jitter=6,scheme='crossed')
            self.assertAlmostEqual(audit_crossed(a,k),1/k)
            self.assertAlmostEqual(np.mean(a.order[:,0]==a.cue),1/k)
            self.assertTrue(isolated_split(a,a.family<7))
            with self.assertRaises(ValueError):isolated_split(a,a.cue==0)
            b=a.cue.copy();b[0]=(b[0]+1)%k
            with self.assertRaises(ValueError):audit_crossed(replace(a,cue=b),k)
            c=a.ticks.copy();c[0,1]+=1
            with self.assertRaises(ValueError):audit_crossed(replace(a,ticks=c),k)
            d=experiment(3,11,k,jitter=6,scheme='coupled',alpha=1)
            self.assertTrue((d.order[:,0]==d.cue).all())

    def test_support(self):
        a=np.eye(4);b=np.eye(4,dtype=bool)
        self.assertEqual(bounds(a,b),(.25,1.))
        self.assertEqual(bounds(a,b|True),(.25,.25))
        self.assertEqual(uniform_bounds(1,4,True),(.25,.25))
        self.assertEqual(uniform_bounds(1,4,False),(.25,1.))
        with self.assertRaises(ValueError):uniform_value([1],[1],4,0.)
        with self.assertRaises(ValueError):uniform_value([0],[-.1],4,.01)
        x,r=uniform_value([1,0],[.25,.25],4,.25)
        self.assertAlmostEqual(x,.5)
        self.assertAlmostEqual(r,2)

    def test_route(self):
        rng=np.random.default_rng(3)
        e=experiment(9,4,4)
        a=rng.normal(size=e.order.shape)
        b=rng.permutation(a.shape[1])
        self.assertTrue(np.array_equal(invariant_readout(a,e.order,4),invariant_readout(a[:,b],e.order[:,b],4)))
        with self.assertRaises(ValueError):invariant_readout(a,e.order,5)
        with self.assertRaises(ValueError):invariant_readout(a,e.order*1.,4)
        v=np.eye(4)
        np.testing.assert_allclose(rotated(v,np.arange(4)),[1,0,0,0])

    def test_mask(self):
        for shape in [(6,6),(9,8)]:
            k=np.prod(shape)
            for j,row in enumerate(neighborhood(*shape)):
                self.assertEqual(exact((~row)[None],shape).tolist(),[j])
            self.assertFalse(len(exact(np.eye(k),shape)))
        a=np.array([[1,0,0],[0,1,0]])
        self.assertTrue(np.array_equal(evidence(np.array([[4],[6]]),a,np.array([1.])),[-1,1,0]))
        np.testing.assert_allclose(pmf(np.zeros(3)),np.full(3,1/3))

    def test_repeated_labels(self):
        z=pd.DataFrame(dict(person=[1,1,2,2],number=[0,1,0,1],sequence=['a','a','a','b']))
        q=query(z,['sequence'])
        self.assertFalse(q[1,0])
        y=np.array([[1,1,0,1],[1,0,1,0]])
        x=score(y,np.ones(4)*.25,2,predict_indices(q))
        np.testing.assert_allclose(x,[.125,.5])
        y=np.array([0,1])
        same=np.tile([1.,0.],(2,1))
        for m,expect in [(same,.5),(np.eye(2),1.),(np.eye(2)[::-1],0)]:
            self.assertEqual(compare(m,y,np.array([0]),np.array([1]))[0].item(),expect)
        np.testing.assert_allclose(adjust([.02,.001,1]),[.04,.003,1])

    def test_clock(self):
        a=np.eye(6,dtype=bool)
        rows=np.vstack([a,a])
        u,t=groups(rows)
        self.assertEqual(balanced(u,6,np.ones(len(rows),bool)),12)
        self.assertEqual(prefix(u,6,np.ones(len(rows),bool)),12)
        self.assertEqual(support(np.arange(12),u,6,1,409),6)
        f=np.arange(36)
        z=np.stack([f%6==3,f%6==4,f//6==0])
        np.testing.assert_array_equal(np.flatnonzero(first_axis(z)),[3])

    def test_odd_covariance(self):
        rng=np.random.default_rng(9)
        x=rng.normal(size=(4,24,5));w=rng.normal(size=13);o,e=split(w)
        v=directed(x,6)
        u=directed(x[:,::-1],6)
        np.testing.assert_allclose(u@o,-v@o,atol=1e-10)
        np.testing.assert_allclose(u@e,v@e,atol=1e-10)
        m=transform(x,o)
        np.testing.assert_allclose(np.einsum('ktc,tc->k',x,m.sum(0)),v@o,atol=1e-10)
        n,k=6,4
        a=rng.normal(size=(n,k,400,4))
        X,Y=forms(a,66,'signed')
        for h in range(k):
            q=cross(X,Y,h)
            self.assertLess(max(t['identity_error']for t in q),1e-10)
            b=rng.normal(size=(n,k))
            self.assertLess(max(abs(t['margin_change'])for t in cross(b,b,h,True)),1e-10)
            r=matrix(X,Y)
            np.testing.assert_allclose(r+r.T,0.,atol=1e-10)


if __name__=='__main__':unittest.main()
