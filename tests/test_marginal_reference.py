from itertools import permutations,product
import unittest
import numpy as np
from marginal_reference import Marginal,Pool,raw,prior_states

def brute(packets,L,route,initial):
    width=2*len(route)
    perm=list(permutations(range(1,width+1)))
    stats=[]
    for choice in product(perm,repeat=(len(packets)+width-1)//width):
        labels=sum(choice,())[:len(packets)]
        each=[]
        for j,c in enumerate(route):
            events=[]
            for key in ([1,2] if c=='H' else [3,4]):
                z=[a[:,j] for a,x in zip(packets,labels,strict=True) if x==key]
                if not z:continue
                data=np.concatenate(z)[-L:]
                if len(data)<L:data[-1]=0.
                events.append((data.mean(),np.mean(data**2)))
            each.append(np.mean(events,0) if events else raw(initial)[j])
        stats.append(each)
    return np.mean(stats,axis=0)

class TestMarginal(unittest.TestCase):
    def test_exhaust(self):
        rng=np.random.default_rng(120)
        for route in ('H','HH','HV'):
            d=len(route)
            init=np.array([[1.7,1.23],[-.3,.987]])[:d]
            packets=[rng.normal(size=(n,d)) for n in [1,5,3,6,1,4,1,12]]
            for L in [3,7,41]:
                m=Marginal(2*d,L,init)
                for j in range(len(packets)+1):
                    np.testing.assert_allclose(m.moments(),brute(packets[:j],L,route,init),rtol=1e-11,atol=1e-11)
                    if j<len(packets):m.consume(packets[j])
    def test_late(self):
        rng=np.random.default_rng(211)
        m=Marginal(2,9,[[0.,1.]])
        past=[]
        for n in [1,3,5,2,3,2,7,1,3,4,6,2,5,2,3,4,1,1,2,5]:
            x=rng.normal(size=(n,1))
            past.append(x);m.consume(x)
            if len(past)%2==0:
                # A given sign is assigned either first or second in each pair.
                got=[]
                for ix in product([0,1],repeat=len(past)//2):
                    v=np.concatenate([past[2*i+k] for i,k in enumerate(ix)])[-9:]
                    if len(v)<9:v[-1]=0.
                    got.append([v.mean(),(v*v).mean()])
                np.testing.assert_allclose(m.moments()[0],np.mean(got,axis=0),atol=1e-12)
        self.assertEqual(m.p.sum(),0.)
    def test_full_equal_length_equivalence(self):
        # At full packet boundaries, if L is a multiple of a constant trial length,
        # expected moments and a w*L raw pool coincide after filling.
        rng=np.random.default_rng(77)
        for w in [2,4]:
            init=np.array([[0.,1.],[1.,2.]])
            m=Marginal(w,12,init);p=Pool(w*12,init)
            for j in range(w*20):
                x=rng.normal(size=(4,2))
                m.consume(x);p.consume(x)
                if (j+1)%w==0 and j+1>=w*3:np.testing.assert_allclose(m.moments(),p.moments(),atol=1e-13)
    def test_causality(self):
        rng=np.random.default_rng(120)
        a=[rng.normal(size=(3,2)) for _ in range(17)]
        make=lambda:Marginal(4,4,[[2,1],[.1,.3]])
        first,_=prior_states(make(),a)
        a[6]*=10
        other,_=prior_states(make(),a)
        np.testing.assert_array_equal(first[:7],other[:7])
        self.assertTrue(np.any(first[7]!=other[7]))
        self.assertFalse((first[:,1,1]<=0).any())
        with self.assertRaises(ValueError):make().consume([])
        with self.assertRaises(ValueError):make().consume([[1,np.nan]])
    def test_twin_schedules(self):
        from marginal_sim import fixture,response
        x,y=fixture('HV',2)
        for method in ('horizon','marginal','actual'):
            a,b=[response('HV',method,x,z) for z in y]
            self.assertEqual(np.array_equal(a[1],b[1]),method!='actual')
            np.testing.assert_array_equal(a[1][0],b[1][0])
    def test_censoring(self):
        from marginal_eval import bounds
        p=np.array([[-1,-1],[0,151],[1,12],[2,10],[1,7]])
        score=bounds(p,np.array([1,0,2,2,1]),np.array([2,1,1,1,1]),np.array([15,151,14,10,7]))
        self.assertEqual(score['unknown'].sum(),1)
        self.assertEqual(score['hit_lower'].sum(),2)
        self.assertEqual(score['hit_upper'].sum(),3)
        self.assertEqual(score['joint'].sum(),3)
    def test_boundary(self):
        from native_signal import Axes
        rng=np.random.default_rng(122)
        v=[rng.normal(size=(n,1)) for n in [3,5,2,4,2,3,4,6,3]]
        c=Marginal(2,11,[[0.,1.]])
        for j,x in enumerate(v):
            c.consume(x)
            if j in [2,5]:
                y=c.moments()
                c.finish_group()
                np.testing.assert_array_equal(c.moments(),y)
            if j<2:continue
            obs=[]
            for b in product([0,1],repeat=6):
                a=Axes(route='H',length=11)
                labels=sum(([1+h,2-h] if k%2==0 else [1+h] for k,h in enumerate(b)),[])
                for z,k in zip(v[:j+1],labels[:j+1],strict=True):a.consume(k,z)
                obs.append(raw(a.affine()))
            np.testing.assert_allclose(c.moments(),np.mean(obs,axis=0),atol=1e-12)
