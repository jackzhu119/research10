"""Check fixed-state power transport, real-signal controls and utility identities."""
import unittest
import itertools
import numpy as np
from scipy.linalg import helmert
from rest_mdm import MOTOR,subset,measured,Conditional,interpolate
from power_state import PowerState,Fitted,CSP,features,powers
from known_loss import complete,physical_views,matrices
from paired_benefit import utility,exchange,ledger
from pre_cue import rail_status,status_table
from personal_quiet import Personal


def source(n,seed):
    r=np.random.default_rng(seed)
    x=r.normal(size=(n,7,70))
    x[:,3]+=.9*x[:,4]
    x[:,1]+=.55*x[:,2]
    x-=x.mean(2,keepdims=True)
    return x,x@x.transpose(0,2,1)


class Spatial(unittest.TestCase):
    def setUp(self):
        self.y=np.arange(52)%2
        self.x=measured(source(52,133)[1],helmert(7))
        self.q=measured(source(20,165)[1],helmert(7))
        self.v,self.truth=source(25,120)
        self.t=measured(self.truth,helmert(7))

    def test_fixed_weights(self):
        m=CSP(self.x,self.y)
        for j,tag in enumerate(MOTOR):
            keep=[n for n in MOTOR if n!=tag]
            p=subset(MOTOR,keep)
            base=measured(self.t,p)
            h=Conditional.from_reference(p,self.q.mean(0))
            for res in [False,True]:
                state=m.compile(self.q,j,residual=res)
                restore=PowerState.unpack(keep,state.compact())
                self.assertEqual(state.compact().size,65)
                full=h.lift(base,res)
                ref=powers(full,m.f)
                np.testing.assert_allclose(state.transform(base,keep),ref,rtol=1.e-10)
                for a in [state,restore]:
                    np.testing.assert_allclose(a.score(base,keep),m.score(full),atol=1.e-9)
                    np.testing.assert_allclose(a.score(base*np.arange(1,26)[:,None,None],keep),m.score(full),atol=1.e-9)
                with self.assertRaises(ValueError):state.score(base,keep[::-1])
                with self.assertRaises(ValueError):state.score(self.t,MOTOR)
                with self.assertRaises(ValueError):PowerState.unpack(keep,state.compact()[:-1])
        with self.assertRaises(ValueError):m.compile(self.q,7)
        with self.assertRaises(ValueError):features(np.zeros((1,4)))

    def test_geometry(self):
        m=CSP(self.x,self.y)
        r=self.q.mean(0)
        l=self.x[self.y==0].mean(0)
        a=self.x[self.y==1].mean(0)
        # Compare normalized class powers to the extremal generalized eigenvalues.
        exp=np.sort(np.linalg.eigvals(np.linalg.solve(a+l,a)))[[0,1,-2,-1]]
        np.testing.assert_allclose(powers(a[None],m.f)[0],exp,atol=1.e-11)
        for j in range(7):
            p=subset(MOTOR,[n for i,n in enumerate(MOTOR)if i!=j])
            u=(p@r@p.T)[None]
            np.testing.assert_allclose(m.compile(self.q,j,True).transform(u,[n for i,n in enumerate(MOTOR)if i!=j]),
                                       powers(r[None],m.f),atol=1.e-10)

    def test_flat_reference(self):
        for lost in [(i,)for i in range(7)]+[(2,3)]:
            keep,p,J=matrices(lost)
            v=self.v.copy()
            v[:,lost]=0.
            q,m=physical_views(self.truth,lost)
            np.testing.assert_allclose(m,measured(v@v.transpose(0,2,1),helmert(7)),atol=1.e-12)
            np.testing.assert_allclose(q,measured(self.t,p),atol=1.e-12)
            r=complete(self.q,q,lost)
            for c in r.values():np.testing.assert_allclose(measured(c,p),q,atol=1.e-10)
            # A zeroed physical trace need not equal the retained-site mean.
            self.assertFalse(np.allclose(m,r['average']))
            if len(lost)==1:
                np.testing.assert_allclose(J,interpolate(lost[0],'spline'))
                np.testing.assert_allclose(r['average'],measured(q,interpolate(lost[0],'average')),atol=1.e-12)
        for bad in [(),(2,2),(-1,),(1,0),(7,)]:
            with self.assertRaises(ValueError):matrices(bad)

    def test_personal_alignment(self):
        q=measured(source(20,83)[1],helmert(7))
        f=Fitted(self.x,self.y,self.q,'tangent')
        m=Personal(self.x,self.y,self.q)
        r=m.prepare(q)
        expected=m.apply(self.t,r)
        np.testing.assert_allclose(f.align(q,self.t),expected['aligned'],atol=1.e-9)
        np.testing.assert_allclose(f.score(self.t)-(f.score(q)-f.anchor).sum()/52.,expected['change'],atol=1.e-9)
        with self.assertRaises(ValueError):Fitted(self.x,self.y,self.q,'unknown')


class Benefit(unittest.TestCase):
    def test_decompose(self):
        y=np.array([0,0,0,1,1])
        instructor=np.array([1,0,1,0,1],bool)
        choices=np.array(list(itertools.product([0,1],repeat=5)),bool)
        a=utility(y,instructor,choices)
        for i,row in enumerate(choices):
            self.assertAlmostEqual(a['ba'][i],((row[:3]==0).mean()+row[3:].mean())/2)
            self.assertAlmostEqual(a['agreement'][i],(instructor==row).mean())
        def pair(k):return a[k],a[k][::-1]
        u=ledger(pair('ba'),pair('aligned_correct'),pair('aligned_wrong'))
        np.testing.assert_allclose(u['balanced_agreement'],np.subtract(*pair('balanced_agreement')),atol=1.e-13)
        np.testing.assert_array_equal(a['flips'],a['corrected_count']+a['spoiled_count'])

    def test_exchange(self):
        g=np.array([1.,-.5,.2,-.2])
        p=np.tile(np.sign(g),(4,1))
        other,k=exchange(g,p,count=5000)
        np.testing.assert_allclose(other,-abs(g)/6)
        # Identity and reversal agree with equal probability 1/6 each.
        self.assertLess(abs(k-1/3),.03)
        self.assertEqual(exchange(g,np.ones((4,4)),count=70)[1],1.)
        with self.assertRaises(ValueError):exchange(g,p*2)


class Hardware(unittest.TestCase):
    def test_flags(self):
        x=np.zeros((6,2,2000),int)
        x[1,1]=7;x[2:,0]=-9
        x[2,0,-1]=0
        v=rail_status(x,[-9,-8],[8,7])
        self.assertEqual(v.sum(),-2)
        np.testing.assert_array_equal(v[:,0],[0,0,0,-1,-1,-1])
        with self.assertRaises(ValueError):rail_status(x.astype(float),[-9,-8],[8,7])
        with self.assertRaises(ValueError):rail_status(x,[-8,-8],[8,7])
        truth=v.copy();truth[1]=0;truth[2,0]=-1;truth[-1,1]=1
        z=status_table(v,truth)
        self.assertEqual((z['positive'],z['alarms'],z['detected'],z['exact_set']),(4,4,3,2))
        self.assertEqual((z['missed_sites'],z['extra_sites'],z['flagged_before_onset']),(2,1,1))
        a=status_table(np.zeros_like(v),np.zeros_like(v))
        self.assertEqual((a['positive'],a['alarms'],a['after_first_alarm']),(0,0,0))
