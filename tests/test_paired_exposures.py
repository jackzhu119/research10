"""Synthetic tests of the repeated two-observer design."""
from types import SimpleNamespace
import unittest,itertools
import numpy as np
from paired_response import orient,dual_scores,solo_scores,pair_test
from paired_timing import contrast,infer_hidden,relative,marginalize
from paired_exposure import by_pair,routed,validate_roster
from dual_views import masks,starts,grouping
from terminal_views import blind_stop
from marker_inference import physical_scores
from relative_times import OFFSETS

class Paired(unittest.TestCase):
    def test_markers(self):
        code=np.r_[np.arange(20,26),np.arange(40,46)]
        a=np.tile(code,(3,1))
        a[1,[3,9]]+=40;a[2,[4,8]]+=140
        np.testing.assert_array_equal(masks(a),np.tile(np.arange(12),(3,1)))
        raw=np.column_stack([a,np.full(3,102)])
        for w in [1,44,71]:
            event=np.repeat(raw.ravel(),w)
            t,z,e,c=starts(event)
            r,l=grouping(t,e)
            d=blind_stop(t,r,e)
            np.testing.assert_array_equal(c,np.tile(np.arange(12),3))
            np.testing.assert_array_equal(z,np.full(36,w))
            np.testing.assert_array_equal(d['stop']-d['ticks'][:,-1],np.full(3,w))
            np.testing.assert_array_equal(r,np.arange(36).reshape(3,12))
            self.assertTrue(d['has_stop'].all())
        # Coarsening precedes run-start detection even when a pulse is mixed.
        x,y,_,_=starts(np.array([0,23,63,163,0,43,0]))
        np.testing.assert_array_equal(x,[1,5]);np.testing.assert_array_equal(y,[3,1])

    def test_all_assignments(self):
        rng=np.random.default_rng(65)
        f=np.array([1,4,6,10])
        configs=np.tile(np.zeros(12,int),(81,1))
        configs[:,f]=[1,2,1,2]
        q=np.zeros_like(configs,float)
        q[:,f]=list(itertools.product([0.,1.,2.],repeat=4))
        d=dual_scores(q,configs)
        self.assertAlmostEqual(d['auc'].mean(),.5)
        self.assertAlmostEqual(d['family'].mean(),.25)
        self.assertAlmostEqual(d['exact'].mean(),1/6)
        np.testing.assert_allclose(d['auc']+dual_scores(-q,configs)['auc'],1.)
        for i,r in enumerate(q[:,f]):
            scores=[sum(r[list(g)])for g in itertools.combinations(range(4),2)]
            truth=r[0]+r[2]
            self.assertAlmostEqual(d['exact'][i],(truth==max(scores))/scores.count(max(scores)))
        with self.assertRaises(ValueError):dual_scores(q,configs*0)

    def test_flip(self):
        rng=np.random.default_rng(53)
        x=rng.normal(size=(9,2,12))
        u=rng.normal(size=(9,12))
        s=np.resize([1,2,0],9)
        a=orient(x,s)
        np.testing.assert_allclose(orient(x+u[:,None,:],s),a)
        np.testing.assert_allclose(orient(x[:,::-1],s),-a)
        p=s>0
        np.testing.assert_allclose(contrast(x,s,p)-contrast(x,s,p,True),a*p[:,None])
        np.testing.assert_allclose(contrast(x,s,p)[~p],x[~p].mean(1))
        with self.assertRaises(ValueError):contrast(x,s,np.ones(9,bool))

    def test_sign_randomization(self):
        v=np.array([.1,.4,.5,-.2,0])
        null=np.array(list(itertools.product([1.,-1.],repeat=len(v))))@v
        self.assertAlmostEqual(pair_test(v),np.mean(abs(null)>=abs(v.sum())-1e-12))
        self.assertAlmostEqual(pair_test(np.ones(6)),1/32)
        self.assertEqual(pair_test(np.zeros(4)),1.)

    def test_roster(self):
        # One item from family 1 is last: the time array must not be sorted.
        code=np.array([[0,4,2,3,5,7,9,10,8,6,11,1]])
        role=np.array([[0,0,2,0,0,2,0,1,0,0,0,1]])
        t=np.arange(12)[None,:];s=t.copy()
        q,k=validate_roster(code,role)
        self.assertTrue(q[0]);self.assertEqual(k[0],2)
        a=SimpleNamespace(clean=code)
        z,y=routed(a,s,role)
        np.testing.assert_array_equal(s,t)
        self.assertEqual(z[0,1],11)
        self.assertEqual(y[0,10],1)
        self.assertEqual(dual_scores(z,y)['exact'][0],1)
        role[role==2]=0
        self.assertEqual(validate_roster(code,role)[1][0],1)
        code[0,-1]=0
        self.assertFalse(validate_roster(code,role)[0][0])
        with self.assertRaises(ValueError):routed(a,s,role)

    def test_identity_marginalization(self):
        rng=np.random.default_rng(468)
        B=rng.normal(size=(50,12))
        clean=np.tile(np.arange(12),(50,1))
        before=np.repeat(B.reshape(-1,2,6).mean(2),6,axis=1)
        p=rng.random(B.shape).argsort(1)
        v=lambda x:np.take_along_axis(x,p,axis=1)
        np.testing.assert_array_equal(marginalize(B,clean),before)
        np.testing.assert_allclose(marginalize(v(B),p),v(before),atol=1.e-14)
        with self.assertRaises(ValueError):marginalize(B,clean*0)

    def test_weighting(self):
        a=SimpleNamespace(session=np.array([1,2,2,2,1,2]),pair=np.array([2,2,2,2,3,3]))
        r=by_pair(a,dict(ch=[0.,1.,1.,1.,1.,1.]))
        self.assertAlmostEqual(r.ch.mean(),.75)
        self.assertFalse(np.isclose(r.ch.mean(),5/6))

    def test_transfer(self):
        rng=np.random.default_rng(87)
        labels=np.tile(np.eye(6,dtype=bool)[[0]],(10,2))
        a=SimpleNamespace(g='bi2014b',clean=np.tile(np.arange(12),(10,1)),post=rng.normal(size=(10,2,12,3)),
            lag=rng.integers(0,8,(10,4,12)),session=np.arange(10)%3,role=labels)
        a.lag[:,3]=0
        M=dict(T=rng.integers(0,9,(20,12)),Y=np.tile(labels,(2,1)),w=np.array([.85,1.2]))
        W=dict(post=rng.normal(size=3))
        p,err=infer_hidden(a,W,M)
        self.assertLess(err,1e-10)
        a.role=~labels
        q,_=infer_hidden(a,W,M)
        for k in p:np.testing.assert_array_equal(p[k],q[k])
        h=lambda k:physical_scores(p[k],labels)['pair']
        np.testing.assert_array_equal(h('eeg'),h('marginalized'))
        np.testing.assert_array_equal(h('eeg'),h('joint_disjoint'))
        np.testing.assert_allclose(h('disjoint'),1/36)
        np.testing.assert_allclose(solo_scores(p['disjoint'],labels)['auc'],.5)

    def test_excluded_clocks(self):
        rng=np.random.default_rng(46)
        src=np.repeat(np.arange(1,8),6)
        D=rng.integers(1,11,(len(src),12))
        a=SimpleNamespace(pair=src[6:],source=src[6:].astype(str),owner=src,ref=D.copy(),D=D[6:].copy())
        K=dict(timing=np.ones(2),joint=np.ones(3),interior=np.ones(1),hybrid11=np.ones(2))
        f=lambda:relative(a,np.zeros_like(a.D),K)[0]
        p=f()
        a.ref[a.owner==2]*=10
        q=f()
        for k in p:np.testing.assert_array_equal(p[k][:6],q[k][:6])
        self.assertFalse(np.allclose(p['timing'],q['timing']))

if __name__=='__main__':unittest.main()
