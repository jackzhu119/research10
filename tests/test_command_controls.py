"""S450–464. Small independent examples, no subject data needed."""
import itertools
import unittest
from types import SimpleNamespace
import numpy as np
from check_strings import common
from command_parity import hist,top,direction_direct
from cyclic_check import conjunction,shifts,stratum
from interval_ranks import ranks,timing,crossref
from relative_times import relations,OFFSETS
from command_traces import node
from common_commands import aggregate,train
from frozen_schedule import erp_cache
from marker_inference import direction,sufficient
from marker_views import windows
from display_conventional import bag,cut,event_erp
from terminal_observers import density

class ApplianceStrata(unittest.TestCase):
    def test_person_id_formats(self):
        for g in ['DL','EL','TV']:
            self.assertEqual(stratum(g+'01','LCD'),stratum(g+'_02','LCD'))
            self.assertEqual(stratum(g+'1','LCD'),g)
        self.assertEqual(stratum('BS1','BS'),'all')
        with self.assertRaises(ValueError):stratum('1','LCD')

class Commands(unittest.TestCase):
    def test_substrings(self):
        rng=np.random.default_rng(102)
        for _ in range(40):
            refs=[rng.integers(0,3,(rng.integers(1,15),2))for k in range(4)]
            def patterns(a):
                return {tuple(map(tuple,a[i:j]))for i in range(len(a))for j in range(i+1,len(a)+1)}
            brute=max((len(v) for x,y in itertools.combinations(map(patterns,refs),2)for v in x&y),default=0)
            self.assertEqual(common(refs),brute)
        self.assertEqual(common([np.arange(5),np.arange(7)]),5)
        self.assertEqual(common([np.ones(12)]),0)

    def test_midrank(self):
        ref=np.array([3,2,1,3])
        np.testing.assert_allclose(ranks(ref,[0,1,3,5],False),[.1,.2,.7,.9])
        for r in [[],[np.nan,3]]:
            with self.assertRaises(ValueError):ranks(r,[1])
        with self.assertRaises(ValueError):timing(np.ones((1,11)),np.ones((2,12)))
        with self.assertRaises(ValueError):timing(np.ones((1,12)),np.zeros((2,12)))

    def test_reference(self):
        x=np.random.default_rng(4).integers(1,20,(24,12))
        person=np.tile(np.repeat([5,8,9],4),2);dev=np.repeat([0,1],12)
        u=crossref(x,person,dev)
        np.testing.assert_array_equal(u,crossref(x**3+5,person,dev))
        np.testing.assert_array_equal(u[0],timing(x[4:12],x[:1])[0])
        x[1:4]+=23;x[12:]+=1000
        np.testing.assert_array_equal(u[0],crossref(x,person,dev)[0])
        self.assertTrue(np.all(u[:,-1,0]==0)and np.all(u[:,:11,1]==0))

    def test_no_hidden_signal(self):
        rng=np.random.default_rng(22)
        w=rng.normal(size=(1600,16))
        t=np.array([0,108,216,756])
        x=w[t[:,None]+np.arange(len(OFFSETS))]
        p=np.array([1,3,0,2])
        m=node(relations(x[p]))[p.argsort()]
        np.testing.assert_array_equal(m,[[1,108],[0,108],[0,0],[1,0]])
        d=rng.normal(size=x.shape)
        np.testing.assert_array_equal(node(relations(d)),np.tile([1,0],(4,1)))
        x*=rng.uniform(.3,5.,size=(4,1,16));x+=rng.uniform(-10,10,size=(4,1,16))
        np.testing.assert_array_equal(m,node(relations(x)))

    def test_event_binning(self):
        rng=np.random.default_rng(21)
        x=rng.normal(size=(9200,16));t=np.arange(60)*129+602
        p=rng.permutation(len(t));c=np.arange(60)%12
        a=cut(x,t,'real',rng)
        np.testing.assert_allclose(event_erp(a),windows(x,t,512,7)[1],atol=2.e-7)
        np.testing.assert_allclose(bag(a[p],c[p]),bag(a,c),atol=1e-12)
        np.testing.assert_allclose(bag(a,c).mean(1),0,atol=1e-12)
        self.assertAlmostEqual(np.mean(bag(a,c)**2),1)
        with self.assertRaises(ValueError):bag(a,c*0)
        with self.assertRaises(ValueError):cut(x,t-601,'real',rng)
        for m in ['clock','fixation']:
            b=cut(x,t,m,rng,x)
            np.testing.assert_array_equal(b[1,:-129],b[0,129:])
        self.assertFalse(relations(cut(x,t,'disjoint',rng)).any())
        # Independent origins in a finite donor have accidental overlap.
        # The control destroys alignment to scheduled lags, not shared provenance.
        q=cut(x,t,'mismatched',rng,x)
        self.assertFalse(np.array_equal(q[1,:-129],q[0,129:]))
        self.assertTrue(np.isin(q[:,0,0],x[:,0]).all())

    def test_density_and_cov(self):
        g=np.array([[1,2,2,11],[1,2,1,0]]);y=g==1
        t=np.array([[0,1,2,3,11,25]])
        np.testing.assert_allclose(density(g,y,t),hist(g,y,t),atol=1e-12)
        x=np.random.default_rng(45).normal(size=(2,4,4))
        np.testing.assert_allclose(direction_direct(x,y),direction([sufficient(x,y)]),atol=1.e-10)

    def test_balance(self):
        ids=np.arange(12)[None,:]
        R=(ids[:,:,None]==np.arange(36)//6)|(ids[:,:,None]==6+np.arange(36)%6)
        z=np.array([[0.,0,0,0,0,0,0,1,0,0,0,0]])
        q=np.vstack([aggregate(R,np.roll(z,i,axis=1))for i in range(12)])
        np.testing.assert_allclose(q.mean(0),0,atol=1e-14)
        np.testing.assert_allclose(aggregate(R,np.ones_like(z)),0)
        np.testing.assert_allclose(top(q)[0].sum(),1)
        self.assertEqual((top(q)[0]!=0).sum(),6)

    def test_held(self):
        rng=np.random.default_rng(264)
        n=40;h=np.arange(n)%5;ids=rng.integers(0,4,n)
        m=np.tile(np.eye(4,dtype=bool),(n,10,1))
        y=m[np.arange(n),:,ids];C=rng.integers(2,18,(n,3,40,2));C[:,:,:,0]%=2
        X=rng.normal(size=(n,40,4))+y[:,:,None]*.1
        a=SimpleNamespace(X=X,C=C,Y=y,y=ids,membership=m,k=4,fold=h,people=np.arange(n))
        def fit():return train(a,erp_cache(a.X,a.Y,a.fold),2)[1]
        p=fit()
        y[h==2]=~y[h==2];ids[h==2]=(ids[h==2]+1)%4
        q=fit()
        for k,s in p.items():np.testing.assert_array_equal(s,q[k])

    def test_cyclic(self):
        y=np.array([2,1,1,0,2]);p=np.eye(3)[y]
        v=shifts(p,y)
        np.testing.assert_allclose(v,[(np.roll(y,-j)==y).mean()for j in range(5)])
        self.assertAlmostEqual(v.mean(),.36)
        self.assertAlmostEqual(conjunction([.05,.01,.04,.1,.9]),.15)
        self.assertEqual(conjunction([1,1,1]),1.)
        with self.assertRaises(ValueError):conjunction([.1,.2])
        with self.assertRaises(ValueError):shifts(p+1,y)

if __name__=='__main__':unittest.main()
